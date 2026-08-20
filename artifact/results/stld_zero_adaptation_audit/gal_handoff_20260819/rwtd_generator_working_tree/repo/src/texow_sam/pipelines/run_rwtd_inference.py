from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from skimage.segmentation import slic
from tqdm import tqdm

from texow_sam.datasets.rwtd import RWTDDataset
from texow_sam.models.openworldsam_wrapper import OWMaskPrediction, OpenWorldSAMWrapper
from texow_sam.models.vlm_helper import TextureVLMHelper
from texow_sam.post.aggregate_to_binary import binary_from_ranked_labels, default_binary_from_labels
from texow_sam.post.labels_to_edges import edge_prob_to_binary, labels_to_edges
from texow_sam.post.merge_masks import merge_prompt_masks
from texow_sam.post.refine_labels import refine_label_map
from texow_sam.prompts.normalize import phrase_to_candidate_words
from texow_sam.prompts.selection import load_prompt_bank, select_prompts_for_image
from texow_sam.utils.io import (
    ensure_dir,
    read_image_rgb,
    save_json,
    write_label_npy,
    write_label_png,
    write_mask_binary,
    write_rgb,
)
from texow_sam.utils.viz import save_prompt_masks_montage, save_standard_visuals


def _make_run_dirs(run_root: Path) -> dict[str, Path]:
    dirs = {
        "root": run_root,
        "masks": run_root / "masks",
        "edges": run_root / "edges",
        "labels_npy": run_root / "labels_npy",
        "labels_png": run_root / "labels_png",
        "prompt_masks": run_root / "prompt_masks",
        "visuals": run_root / "visuals",
        "explain": run_root / "explainability",
    }
    for p in dirs.values():
        ensure_dir(p)
    return dirs


def _fill_edges_to_labels(edge_binary: np.ndarray) -> np.ndarray:
    """Convert edge map to full label map via connected components + nearest fill."""
    inv = (edge_binary == 0).astype(np.uint8)
    n, comp = cv2.connectedComponents(inv)
    labels = comp.astype(np.int32)

    # fill edge pixels by nearest non-edge component
    bg = inv == 0
    if np.any(bg) and np.any(~bg):
        from scipy.ndimage import distance_transform_edt

        _, inds = distance_transform_edt(bg, return_indices=True)
        rr, cc = inds
        labels[bg] = labels[rr[bg], cc[bg]]
    return labels


def _baseline_multik(image_rgb: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    bcfg = cfg["baseline"]
    sp_cfg = bcfg["superpixels"]

    superpixels = slic(
        image_rgb,
        n_segments=int(sp_cfg["n_segments"]),
        compactness=float(sp_cfg["compactness"]),
        sigma=float(sp_cfg["sigma"]),
        start_label=0,
        channel_axis=2,
    ).astype(np.int32)

    h, w = superpixels.shape
    nseg = int(superpixels.max()) + 1

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    feats = np.zeros((nseg, 7), dtype=np.float32)
    for sid in range(nseg):
        m = superpixels == sid
        pix = lab[m]
        feats[sid, 0:3] = pix.mean(axis=0)
        feats[sid, 3:6] = pix.std(axis=0)
        feats[sid, 6] = float(grad[m].mean())

    # normalize features
    feats = (feats - feats.mean(axis=0, keepdims=True)) / np.maximum(feats.std(axis=0, keepdims=True), 1e-6)

    mk = bcfg["multik"]
    k_min = int(mk["k_min"])
    k_max = int(mk["k_max"])
    edge_prob = np.zeros((h, w), dtype=np.float32)
    used_k = 0
    best_labels = None
    best_sil = -1.0

    for k in range(k_min, k_max + 1):
        if k < 2 or k >= nseg:
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=int(cfg["runtime"]["seed"]))
        sp_lab = km.fit_predict(feats).astype(np.int32)
        try:
            sil = float(silhouette_score(feats, sp_lab)) if len(np.unique(sp_lab)) > 1 else -1.0
        except Exception:
            sil = -1.0
        if sil > best_sil:
            best_sil = sil
            best_labels = sp_lab.copy()
        lbl = sp_lab[superpixels]
        e = labels_to_edges(lbl, thin=False).astype(np.float32)
        edge_prob += e
        used_k += 1

    if used_k == 0:
        # fallback: simple 2-cluster KMeans on superpixel features
        km = KMeans(n_clusters=min(2, nseg), n_init=10, random_state=int(cfg["runtime"]["seed"]))
        sp_lab = km.fit_predict(feats).astype(np.int32)
        best_labels = sp_lab.copy()
        lbl = sp_lab[superpixels]
        edge_prob = labels_to_edges(lbl, thin=False).astype(np.float32)
        used_k = 1

    edge_prob /= float(used_k)
    edge_bin = edge_prob_to_binary(
        edge_prob,
        threshold=float(mk.get("edge_threshold", 0.45)),
        thin=bool(cfg["inference"]["edges"].get("thin", True)),
    )

    # For region labels, use the best-silhouette clustering labels directly.
    # This avoids degenerate single-component label maps caused by thin-edge component filling.
    if best_labels is None:
        km = KMeans(n_clusters=min(2, nseg), n_init=10, random_state=int(cfg["runtime"]["seed"]))
        best_labels = km.fit_predict(feats).astype(np.int32)

    label_map = best_labels[superpixels].astype(np.int32) + 1
    if len(np.unique(label_map)) <= 1:
        label_map = _fill_edges_to_labels(edge_bin).astype(np.int32)
    meta = {"mode": "baseline_multik", "k_used": used_k, "n_superpixels": int(nseg), "best_silhouette": float(best_sil)}
    return label_map.astype(np.int32), edge_bin.astype(np.uint8), meta


def _save_prompt_masks_if_needed(
    run_dirs: dict[str, Path],
    image_id: str,
    prompt_entries: list[dict[str, Any]],
    prompt_preds: dict[str, list[OWMaskPrediction]],
    image_rgb: np.ndarray,
    save_prompt_masks: bool,
) -> None:
    if not save_prompt_masks:
        return

    per_prompt_for_montage: list[tuple[str, np.ndarray]] = []
    for i, entry in enumerate(prompt_entries, start=1):
        prompt = str(entry["prompt"])
        preds = prompt_preds.get(prompt, [])
        if not preds:
            continue
        # union of instances for visualization
        u = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
        for j, p in enumerate(preds):
            u = np.logical_or(u > 0, p.mask > 0).astype(np.uint8)
            write_mask_binary(run_dirs["prompt_masks"] / f"{image_id}_p{i:02d}_m{j:02d}.png", p.mask)
        per_prompt_for_montage.append((f"{entry.get('word', 'w')} ({i})", u))

    if per_prompt_for_montage:
        save_prompt_masks_montage(
            run_dirs["prompt_masks"] / f"{image_id}_prompt_montage.png",
            image_rgb=image_rgb,
            prompt_masks=per_prompt_for_montage,
        )


def _build_vlm_prompt_entries(texture_phrases: list[str]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    for idx, phrase in enumerate(texture_phrases, start=1):
        p = str(phrase).strip()
        if not p:
            continue
        key = p.lower()
        if key in seen_prompts:
            continue
        seen_prompts.add(key)
        toks = phrase_to_candidate_words(p)
        word = toks[0] if toks else f"tex_{idx}"
        entries.append(
            {
                "rank": len(entries) + 1,
                "word": word,
                "canonical": word,
                "source": "vlm_freeform",
                "template": "freeform",
                "prompt": p,
                "combined_score": float(max(0.0, 1.0 - 0.05 * (len(entries)))),
                "mean_coverage": 0.0,
                "mean_stability_iou": 0.0,
                "failure_rate": 0.0,
                "num_images": 0,
            }
        )
    return entries


def _window_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ay0, ay1, ax0, ax1 = a
    by0, by1, bx0, bx1 = b
    iy0 = max(ay0, by0)
    ix0 = max(ax0, bx0)
    iy1 = min(ay1, by1)
    ix1 = min(ax1, bx1)
    if iy1 <= iy0 or ix1 <= ix0:
        return 0.0
    inter = float((iy1 - iy0) * (ix1 - ix0))
    area_a = float((ay1 - ay0) * (ax1 - ax0))
    area_b = float((by1 - by0) * (bx1 - bx0))
    union = max(1.0, area_a + area_b - inter)
    return inter / union


def _iter_starts(limit: int, win: int, stride: int) -> list[int]:
    if win >= limit:
        return [0]
    starts = list(range(0, limit - win + 1, max(1, stride)))
    if starts[-1] != limit - win:
        starts.append(limit - win)
    return starts


def _texture_complexity(gray_float: np.ndarray) -> float:
    gx = cv2.Sobel(gray_float, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_float, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    return float(0.6 * grad.mean() + 0.4 * gray_float.std())


def _generate_inference_windows(
    image_hw: tuple[int, int],
    multiscale_cfg: dict[str, Any],
    scan_regions: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    h, w = image_hw
    enabled = bool(multiscale_cfg.get("enabled", False))
    if not enabled:
        return [{"y0": 0, "y1": h, "x0": 0, "x1": w, "source": "full", "scale": 1.0}]

    windows: list[dict[str, Any]] = [{"y0": 0, "y1": h, "x0": 0, "x1": w, "source": "full", "scale": 1.0}]
    dedup_iou = float(multiscale_cfg.get("dedup_iou", 0.93))
    stride_ratio = float(multiscale_cfg.get("grid_stride_ratio", 0.55))
    scales = [float(s) for s in multiscale_cfg.get("scales", [1.0, 0.78, 0.58])]
    scales = sorted({max(0.2, min(1.0, s)) for s in scales}, reverse=True)

    # Region-first windows from scan labels (when available).
    if bool(multiscale_cfg.get("include_region_windows", True)) and scan_regions:
        margin = float(multiscale_cfg.get("region_margin_ratio", 0.10))
        topk = int(multiscale_cfg.get("region_window_topk", 4))
        min_ratio = float(multiscale_cfg.get("min_region_window_ratio", 0.18))
        min_h = int(max(24, round(h * min_ratio)))
        min_w = int(max(24, round(w * min_ratio)))
        for reg in scan_regions[:topk]:
            bbox = reg.get("bbox_xyxy", [])
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = [int(v) for v in bbox]
            bh = max(1, y1 - y0)
            bw = max(1, x1 - x0)
            my = max(3, int(round(bh * margin)))
            mx = max(3, int(round(bw * margin)))
            y0 = max(0, y0 - my)
            x0 = max(0, x0 - mx)
            y1 = min(h, y1 + my)
            x1 = min(w, x1 + mx)
            if (y1 - y0) < min_h:
                c = (y0 + y1) // 2
                y0 = max(0, c - min_h // 2)
                y1 = min(h, y0 + min_h)
            if (x1 - x0) < min_w:
                c = (x0 + x1) // 2
                x0 = max(0, c - min_w // 2)
                x1 = min(w, x0 + min_w)
            cand = (y0, y1, x0, x1)
            if any(_window_iou(cand, (int(d["y0"]), int(d["y1"]), int(d["x0"]), int(d["x1"]))) >= dedup_iou for d in windows):
                continue
            windows.append({"y0": y0, "y1": y1, "x0": x0, "x1": x1, "source": "region", "scale": float((y1 - y0) / max(1, h))})

    # Grid windows across zoom levels.
    for s in scales:
        if s >= 0.995:
            continue
        win_h = int(max(24, round(h * s)))
        win_w = int(max(24, round(w * s)))
        sy = max(1, int(round(win_h * stride_ratio)))
        sx = max(1, int(round(win_w * stride_ratio)))
        for y0 in _iter_starts(h, win_h, sy):
            y1 = min(h, y0 + win_h)
            for x0 in _iter_starts(w, win_w, sx):
                x1 = min(w, x0 + win_w)
                cand = (y0, y1, x0, x1)
                if any(_window_iou(cand, (int(d["y0"]), int(d["y1"]), int(d["x0"]), int(d["x1"]))) >= dedup_iou for d in windows):
                    continue
                windows.append({"y0": y0, "y1": y1, "x0": x0, "x1": x1, "source": "grid", "scale": float(s)})

    max_windows = int(multiscale_cfg.get("max_windows", 14))
    if len(windows) > max_windows:
        # Keep full-image window, then prefer region windows, then larger grid windows.
        full = [w0 for w0 in windows if w0["source"] == "full"]
        region = [w0 for w0 in windows if w0["source"] == "region"]
        grid = [w0 for w0 in windows if w0["source"] == "grid"]
        grid = sorted(grid, key=lambda z: float((z["y1"] - z["y0"]) * (z["x1"] - z["x0"])), reverse=True)
        windows = (full + region + grid)[:max_windows]
    return windows


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa = a > 0
    bb = b > 0
    inter = float(np.logical_and(aa, bb).sum())
    if inter <= 0.0:
        return 0.0
    union = float(np.logical_or(aa, bb).sum())
    return inter / max(1.0, union)


def _segment_prompt_with_windows(
    ow: OpenWorldSAMWrapper,
    image_rgb: np.ndarray,
    prompt: str,
    max_instances: int,
    use_cache: bool,
    multiscale_cfg: dict[str, Any],
    scan_regions: list[dict[str, Any]] | None = None,
) -> tuple[list[OWMaskPrediction], dict[str, Any]]:
    h, w = image_rgb.shape[:2]
    windows = _generate_inference_windows(image_hw=(h, w), multiscale_cfg=multiscale_cfg, scan_regions=scan_regions)

    min_mask_ratio = float(multiscale_cfg.get("min_mask_ratio", 0.002))
    reject_fullmask_ratio = float(multiscale_cfg.get("reject_fullmask_ratio", 0.97))
    min_texture_complexity = float(multiscale_cfg.get("min_texture_complexity", 0.018))
    per_prompt_cap = int(multiscale_cfg.get("max_masks_per_prompt", 12))
    dedup_mask_iou = float(multiscale_cfg.get("dedup_mask_iou", 0.96))

    all_preds: list[OWMaskPrediction] = []
    skipped_low_complexity = 0
    attempted = 0
    for wi, win in enumerate(windows):
        y0, y1 = int(win["y0"]), int(win["y1"])
        x0, x1 = int(win["x0"]), int(win["x1"])
        crop = image_rgb[y0:y1, x0:x1]
        if crop.size == 0:
            continue

        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        complexity = _texture_complexity(gray)
        if win["source"] != "full" and complexity < min_texture_complexity:
            skipped_low_complexity += 1
            continue

        attempted += 1
        preds = ow.segment(
            image_rgb=crop,
            prompt=prompt,
            max_instances=max_instances,
            use_cache=use_cache,
        )
        for pi, pred in enumerate(preds):
            m = (pred.mask > 0).astype(np.uint8)
            if m.size == 0:
                continue
            area_ratio = float(m.mean())
            if area_ratio < min_mask_ratio:
                continue
            if area_ratio > reject_fullmask_ratio and win["source"] != "full":
                continue
            gmask = np.zeros((h, w), dtype=np.uint8)
            gmask[y0:y1, x0:x1] = m
            win_area_ratio = float(((y1 - y0) * (x1 - x0)) / max(1.0, h * w))
            score = float(pred.score)
            score *= float(np.clip(1.0 + 0.18 * (1.0 - win_area_ratio), 0.92, 1.22))
            if win["source"] == "region":
                score *= 1.10
            all_preds.append(
                OWMaskPrediction(
                    mask=gmask,
                    score=score,
                    prompt=prompt,
                    info={
                        "window_idx": wi,
                        "window": [y0, y1, x0, x1],
                        "window_source": str(win["source"]),
                        "window_scale": float(win["scale"]),
                        "window_texture_complexity": float(complexity),
                        "local_area_ratio": area_ratio,
                        "instance_idx": int(pi),
                    },
                )
            )

    if not all_preds:
        # Safety fallback to standard full-image inference.
        fallback = ow.segment(
            image_rgb=image_rgb,
            prompt=prompt,
            max_instances=max_instances,
            use_cache=use_cache,
        )
        return fallback, {
            "num_windows_total": int(len(windows)),
            "num_windows_attempted": int(attempted),
            "num_windows_skipped_low_complexity": int(skipped_low_complexity),
            "num_masks_before_dedup": int(len(fallback)),
            "num_masks_after_dedup": int(len(fallback)),
            "used_full_image_fallback": True,
        }

    # Deduplicate near-identical masks from overlapping windows.
    all_preds = sorted(all_preds, key=lambda p: float(p.score), reverse=True)
    kept: list[OWMaskPrediction] = []
    for pred in all_preds:
        if any(_mask_iou(pred.mask, q.mask) >= dedup_mask_iou for q in kept):
            continue
        kept.append(pred)
        if len(kept) >= per_prompt_cap:
            break

    return kept, {
        "num_windows_total": int(len(windows)),
        "num_windows_attempted": int(attempted),
        "num_windows_skipped_low_complexity": int(skipped_low_complexity),
        "num_masks_before_dedup": int(len(all_preds)),
        "num_masks_after_dedup": int(len(kept)),
        "used_full_image_fallback": False,
    }


def run_rwtd_inference(
    cfg: dict[str, Any],
    run_id: str,
    prompt_strategy: str | None,
    mode: str,
    logger,
) -> dict[str, Any]:
    """Run RWTD inference.

    mode:
      - openworldsam: calibrated prompt bank + OpenWorldSAM
      - vlm_freeform: VLM texture descriptions -> OpenWorldSAM free-form prompts
      - baseline_multik: no OpenWorldSAM baseline
    """
    paths = cfg["paths"]
    rwtd_root = Path(paths["rwtd_root"]).expanduser()
    out_root = ensure_dir(Path(paths["out_dir"]).expanduser() / "rwtd_runs" / run_id)
    run_dirs = _make_run_dirs(out_root)

    ds = RWTDDataset(
        root=rwtd_root,
        images_dir=str(cfg["rwtd"]["images_dir"]),
        masks_dir=str(cfg["rwtd"]["masks_dir"]),
        image_exts=cfg["rwtd"]["image_exts"],
        require_masks=False,
    )

    prompt_strategy = prompt_strategy or cfg["inference"]["prompts_per_image"]["strategy"]
    k = int(cfg["inference"]["prompts_per_image"]["k"])
    multiscale_cfg = dict(cfg["inference"].get("multiscale", {}))

    cache_dir = ensure_dir(Path(paths["cache_dir"]).expanduser())
    bank: list[dict[str, Any]] = []
    ow = None
    vlm_helper = None

    if mode in {"openworldsam", "vlm_freeform"}:
        ow_cfg = cfg["openworldsam"]
        ow = OpenWorldSAMWrapper(
            repo_path=Path(ow_cfg["repo_submodule_or_path"]).expanduser() if ow_cfg.get("repo_submodule_or_path") else None,
            cache_dir=ensure_dir(cache_dir / "openworldsam"),
            device=str(ow_cfg.get("device", "cuda")),
            precision=str(ow_cfg.get("precision", "fp16")),
            batch_size=int(ow_cfg.get("batch_size", 1)),
            infer_cmd_template=str(ow_cfg.get("infer_cmd_template", "")),
            command_timeout_sec=int(ow_cfg.get("command_timeout_sec", 180)),
            demo_config_file=str(ow_cfg.get("demo_config_file", "")),
            weights_path=str(ow_cfg.get("weights_path", "")),
        )
        logger.info("OpenWorldSAM backend: %s (%s)", ow.backend, ow.init_message)
        if not ow.available:
            raise RuntimeError(
                f"{mode} mode requested but OpenWorldSAM backend unavailable. "
                f"Details: {ow.init_message}"
            )

    if mode == "openworldsam":
        bank_path = cache_dir / "calibration" / "prompt_bank.json"
        bank = load_prompt_bank(bank_path)

    if mode == "vlm_freeform":
        vcfg = cfg["inference"].get("vlm_freeform", {})
        vlm_helper = TextureVLMHelper(
            model_name=str(vcfg.get("model_name", "Salesforce/blip2-opt-2.7b")),
            device=str(vcfg.get("device", cfg["openworldsam"].get("device", "cuda"))),
            scan_cfg=dict(vcfg.get("scan", {})),
            vlm_cfg=dict(vcfg.get("qwen", {})),
        )
        logger.info("VLM helper backend: %s available=%s", vlm_helper.backend, bool(vlm_helper.available))

    rows: list[dict[str, Any]] = []

    for item in tqdm(ds.items, desc=f"infer_{mode}"):
        image_id = item.image_id
        image_rgb = read_image_rgb(item.image_path)

        explain: dict[str, Any] = {
            "image_id": image_id,
            "mode": mode,
            "prompt_strategy": prompt_strategy,
            "selected_prompts": [],
            "merge": {},
        }

        if mode == "baseline_multik":
            label_map, edge_map, base_meta = _baseline_multik(image_rgb=image_rgb, cfg=cfg)
            explain["baseline"] = base_meta
            selected_prompts: list[dict[str, Any]] = []
            prompt_preds: dict[str, list[OWMaskPrediction]] = {}

        elif mode == "openworldsam":
            sel = select_prompts_for_image(
                strategy=prompt_strategy,
                image_rgb=image_rgb,
                bank=bank,
                k=k,
                use_vlm=True,
            )
            selected_prompts = sel.prompts
            explain["selection"] = sel.explain
            explain["selected_prompts"] = selected_prompts

            prompt_preds: dict[str, list[OWMaskPrediction]] = {}
            prompt_infer_stats: list[dict[str, Any]] = []
            for entry in selected_prompts:
                prompt = str(entry["prompt"])
                try:
                    preds, infer_stats = _segment_prompt_with_windows(
                        ow=ow,
                        image_rgb=image_rgb,
                        prompt=prompt,
                        max_instances=3,
                        use_cache=True,
                        multiscale_cfg=multiscale_cfg,
                        scan_regions=None,
                    )
                except Exception as exc:
                    preds = []
                    explain.setdefault("prompt_errors", []).append({"prompt": prompt, "error": str(exc)})
                    infer_stats = {
                        "error": str(exc),
                        "num_windows_total": 0,
                        "num_windows_attempted": 0,
                        "num_masks_before_dedup": 0,
                        "num_masks_after_dedup": 0,
                    }
                prompt_preds[prompt] = preds
                prompt_infer_stats.append({"prompt": prompt, **infer_stats})

            explain["prompt_inference"] = prompt_infer_stats

            label_map, merge_report = merge_prompt_masks(
                prompt_entries=selected_prompts,
                prompt_predictions=prompt_preds,
                image_hw=image_rgb.shape[:2],
                allow_overlap=bool(cfg["inference"]["merging"]["allow_overlap"]),
                overlap_resolution=str(cfg["inference"]["merging"]["overlap_resolution"]),
                fill_unassigned=str(cfg["inference"]["merging"].get("fill_unassigned", "nearest")),
            )
            explain["merge"] = merge_report

            _save_prompt_masks_if_needed(
                run_dirs=run_dirs,
                image_id=image_id,
                prompt_entries=selected_prompts,
                prompt_preds=prompt_preds,
                image_rgb=image_rgb,
                save_prompt_masks=bool(cfg["inference"].get("save_prompt_masks", True)),
            )

            # derive edge from final labels for consistent post-processing
            edge_map = labels_to_edges(
                label_map,
                thin=bool(cfg["inference"]["edges"].get("thin", True)),
            )
        else:
            # vlm_freeform mode
            vcfg = cfg["inference"].get("vlm_freeform", {})
            min_regions = int(vcfg.get("min_regions", 2))
            max_regions = int(vcfg.get("max_regions", 6))
            fallback_topk = int(vcfg.get("fallback_topk", 4))
            max_instances = int(vcfg.get("max_instances", 2))

            desc = vlm_helper.describe_major_textures(
                image_rgb=image_rgb,
                min_regions=min_regions,
                max_regions=max_regions,
            )
            scan_regions = list(desc.get("scan_regions", [])) if isinstance(desc, dict) else []
            selected_prompts = _build_vlm_prompt_entries(list(desc.get("textures", [])))
            if not selected_prompts:
                fallback_phrases = vlm_helper.describe_texture_phrases(image_rgb=image_rgb, topk=fallback_topk)
                selected_prompts = _build_vlm_prompt_entries(fallback_phrases)

            explain["vlm_freeform"] = desc
            explain["selected_prompts"] = selected_prompts
            explain["selection"] = {
                "strategy": "vlm_freeform",
                "num_prompts": len(selected_prompts),
                "vlm_backend": vlm_helper.backend,
                "vlm_available": bool(vlm_helper.available),
            }

            prompt_preds = {}
            prompt_infer_stats = []
            for entry in selected_prompts:
                prompt = str(entry["prompt"])
                try:
                    preds, infer_stats = _segment_prompt_with_windows(
                        ow=ow,
                        image_rgb=image_rgb,
                        prompt=prompt,
                        max_instances=max_instances,
                        use_cache=True,
                        multiscale_cfg=multiscale_cfg,
                        scan_regions=scan_regions,
                    )
                except Exception as exc:
                    preds = []
                    explain.setdefault("prompt_errors", []).append({"prompt": prompt, "error": str(exc)})
                    infer_stats = {
                        "error": str(exc),
                        "num_windows_total": 0,
                        "num_windows_attempted": 0,
                        "num_masks_before_dedup": 0,
                        "num_masks_after_dedup": 0,
                    }
                prompt_preds[prompt] = preds
                prompt_infer_stats.append({"prompt": prompt, **infer_stats})

            explain["prompt_inference"] = prompt_infer_stats

            label_map, merge_report = merge_prompt_masks(
                prompt_entries=selected_prompts,
                prompt_predictions=prompt_preds,
                image_hw=image_rgb.shape[:2],
                allow_overlap=bool(cfg["inference"]["merging"]["allow_overlap"]),
                overlap_resolution=str(cfg["inference"]["merging"]["overlap_resolution"]),
                fill_unassigned=str(cfg["inference"]["merging"].get("fill_unassigned", "nearest")),
            )
            explain["merge"] = merge_report

            _save_prompt_masks_if_needed(
                run_dirs=run_dirs,
                image_id=image_id,
                prompt_entries=selected_prompts,
                prompt_preds=prompt_preds,
                image_rgb=image_rgb,
                save_prompt_masks=bool(cfg["inference"].get("save_prompt_masks", True)),
            )

            edge_map = labels_to_edges(
                label_map,
                thin=bool(cfg["inference"]["edges"].get("thin", True)),
            )

        label_map = refine_label_map(
            label_map,
            min_component_area=int(cfg["inference"]["merging"]["min_component_area"]),
            smooth_kernel=int(cfg["inference"]["merging"]["smooth_kernel"]),
        )

        edge_map = labels_to_edges(label_map, thin=bool(cfg["inference"]["edges"].get("thin", True)))
        bin_cfg = cfg["inference"].get("binary", {})
        bin_strategy = str(bin_cfg.get("strategy", "ranked_coverage" if mode == "openworldsam" else "default"))
        if mode == "openworldsam" and bin_strategy == "ranked_coverage":
            binary_mask = binary_from_ranked_labels(
                label_map=label_map,
                target_area_ratio=float(bin_cfg.get("target_area_ratio", 0.60)),
                max_labels=int(bin_cfg["max_labels"]) if bin_cfg.get("max_labels") is not None else None,
            )
        else:
            binary_mask = default_binary_from_labels(label_map)

        # save outputs
        write_mask_binary(run_dirs["masks"] / f"{image_id}.png", binary_mask)
        write_mask_binary(run_dirs["edges"] / f"{image_id}.png", edge_map)
        write_label_npy(run_dirs["labels_npy"] / f"{image_id}.npy", label_map)
        write_label_png(run_dirs["labels_png"] / f"{image_id}.png", label_map)

        save_standard_visuals(
            out_dir=run_dirs["visuals"],
            stem=image_id,
            image_rgb=image_rgb,
            label_map=label_map,
            edge_map=edge_map,
            binary_mask=binary_mask,
        )

        save_json(run_dirs["explain"] / f"{image_id}.json", explain)

        rows.append(
            {
                "image_id": image_id,
                "mode": mode,
                "num_labels": int(len(np.unique(label_map))),
                "mask_fg_ratio": float(binary_mask.mean()),
                "edge_ratio": float(edge_map.mean()),
                "num_prompts": int(len(selected_prompts)) if mode != "baseline_multik" else 0,
            }
        )

    summary = {
        "run_id": run_id,
        "mode": mode,
        "prompt_strategy": prompt_strategy,
        "num_images": len(rows),
        "out_dir": str(out_root),
    }
    (out_root / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_root / "run_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return summary


def run_on_folder_inference(
    cfg: dict[str, Any],
    image_paths: list[Path],
    out_root: Path,
    prompt_strategy: str,
    mode: str,
    logger,
) -> dict[str, Any]:
    """Folder inference utility used by scripts/run_on_folder.py.

    For non-RWTD folder mode, this reuses the same inference core but bypasses RWTD indexing.
    """
    out_root = ensure_dir(out_root)
    run_dirs = _make_run_dirs(out_root)

    paths = cfg["paths"]
    cache_dir = ensure_dir(Path(paths["cache_dir"]).expanduser())
    multiscale_cfg = dict(cfg["inference"].get("multiscale", {}))
    bank = load_prompt_bank(cache_dir / "calibration" / "prompt_bank.json") if mode == "openworldsam" else []

    ow = None
    vlm_helper = None
    if mode in {"openworldsam", "vlm_freeform"}:
        ow_cfg = cfg["openworldsam"]
        ow = OpenWorldSAMWrapper(
            repo_path=Path(ow_cfg["repo_submodule_or_path"]).expanduser() if ow_cfg.get("repo_submodule_or_path") else None,
            cache_dir=ensure_dir(cache_dir / "openworldsam"),
            device=str(ow_cfg.get("device", "cuda")),
            precision=str(ow_cfg.get("precision", "fp16")),
            batch_size=int(ow_cfg.get("batch_size", 1)),
            infer_cmd_template=str(ow_cfg.get("infer_cmd_template", "")),
            command_timeout_sec=int(ow_cfg.get("command_timeout_sec", 180)),
            demo_config_file=str(ow_cfg.get("demo_config_file", "")),
            weights_path=str(ow_cfg.get("weights_path", "")),
        )
        if not ow.available:
            raise RuntimeError(f"OpenWorldSAM unavailable: {ow.init_message}")
    if mode == "vlm_freeform":
        vcfg = cfg["inference"].get("vlm_freeform", {})
        vlm_helper = TextureVLMHelper(
            model_name=str(vcfg.get("model_name", "Salesforce/blip2-opt-2.7b")),
            device=str(vcfg.get("device", cfg["openworldsam"].get("device", "cuda"))),
            scan_cfg=dict(vcfg.get("scan", {})),
            vlm_cfg=dict(vcfg.get("qwen", {})),
        )

    for p in tqdm(image_paths, desc="run_on_folder"):
        image_id = p.stem
        img = read_image_rgb(p)

        if mode == "baseline_multik":
            label_map, _, _ = _baseline_multik(img, cfg)
        elif mode == "openworldsam":
            sel = select_prompts_for_image(strategy=prompt_strategy, image_rgb=img, bank=bank, k=int(cfg["inference"]["prompts_per_image"]["k"]))
            prompt_preds: dict[str, list[OWMaskPrediction]] = {}
            for e in sel.prompts:
                prompt = str(e["prompt"])
                preds, _ = _segment_prompt_with_windows(
                    ow=ow,
                    image_rgb=img,
                    prompt=prompt,
                    max_instances=3,
                    use_cache=True,
                    multiscale_cfg=multiscale_cfg,
                    scan_regions=None,
                )
                prompt_preds[prompt] = preds
            label_map, _ = merge_prompt_masks(
                prompt_entries=sel.prompts,
                prompt_predictions=prompt_preds,
                image_hw=img.shape[:2],
                allow_overlap=bool(cfg["inference"]["merging"]["allow_overlap"]),
                overlap_resolution=str(cfg["inference"]["merging"]["overlap_resolution"]),
                fill_unassigned=str(cfg["inference"]["merging"].get("fill_unassigned", "nearest")),
            )
        else:
            vcfg = cfg["inference"].get("vlm_freeform", {})
            desc = vlm_helper.describe_major_textures(
                image_rgb=img,
                min_regions=int(vcfg.get("min_regions", 2)),
                max_regions=int(vcfg.get("max_regions", 6)),
            )
            scan_regions = list(desc.get("scan_regions", [])) if isinstance(desc, dict) else []
            entries = _build_vlm_prompt_entries(list(desc.get("textures", [])))
            if not entries:
                entries = _build_vlm_prompt_entries(vlm_helper.describe_texture_phrases(img, topk=int(vcfg.get("fallback_topk", 4))))
            prompt_preds = {}
            max_instances = int(vcfg.get("max_instances", 2))
            for e in entries:
                prompt = str(e["prompt"])
                preds, _ = _segment_prompt_with_windows(
                    ow=ow,
                    image_rgb=img,
                    prompt=prompt,
                    max_instances=max_instances,
                    use_cache=True,
                    multiscale_cfg=multiscale_cfg,
                    scan_regions=scan_regions,
                )
                prompt_preds[prompt] = preds
            label_map, _ = merge_prompt_masks(
                prompt_entries=entries,
                prompt_predictions=prompt_preds,
                image_hw=img.shape[:2],
                allow_overlap=bool(cfg["inference"]["merging"]["allow_overlap"]),
                overlap_resolution=str(cfg["inference"]["merging"]["overlap_resolution"]),
                fill_unassigned=str(cfg["inference"]["merging"].get("fill_unassigned", "nearest")),
            )

        label_map = refine_label_map(
            label_map,
            min_component_area=int(cfg["inference"]["merging"]["min_component_area"]),
            smooth_kernel=int(cfg["inference"]["merging"]["smooth_kernel"]),
        )
        edge_map = labels_to_edges(label_map, thin=bool(cfg["inference"]["edges"].get("thin", True)))
        binary = default_binary_from_labels(label_map)

        write_mask_binary(run_dirs["masks"] / f"{image_id}.png", binary)
        write_mask_binary(run_dirs["edges"] / f"{image_id}.png", edge_map)
        write_label_npy(run_dirs["labels_npy"] / f"{image_id}.npy", label_map)
        write_label_png(run_dirs["labels_png"] / f"{image_id}.png", label_map)
        save_standard_visuals(run_dirs["visuals"], image_id, img, label_map, edge_map, binary)

    return {"num_images": len(image_paths), "out_dir": str(out_root), "mode": mode}
