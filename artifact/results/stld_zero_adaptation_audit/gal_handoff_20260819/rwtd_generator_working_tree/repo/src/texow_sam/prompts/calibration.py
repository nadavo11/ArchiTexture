from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from texow_sam.datasets.dtd import DTDDataset
from texow_sam.datasets.ptd import PTDDataset
from texow_sam.models.openworldsam_wrapper import OpenWorldSAMWrapper
from texow_sam.prompts.vocab import PromptWord, build_prompt_words
from texow_sam.utils.geometry import (
    apply_color_jitter_small,
    apply_flip,
    invert_crop_resize_mask,
    invert_flip_mask,
    random_crop_resize,
)
from texow_sam.utils.io import ensure_dir, read_image_rgb, save_json, write_csv
from texow_sam.utils.metrics import iou_binary


@dataclass
class TemplateStats:
    word: str
    canonical: str
    source: str
    template: str
    prompt: str
    num_images: int
    mean_coverage: float
    mean_stability_iou: float
    failure_rate: float
    combined_score: float
    keep: bool
    reason: str


def _normalize_class_name(name: str) -> str:
    return name.lower().strip().replace("_", "-").replace(" ", "-")


def _coverage_closeness(cov: float, target: float = 0.6) -> float:
    val = 1.0 - abs(cov - target) / max(1e-6, target)
    return float(max(0.0, min(1.0, val)))


def _combined_score(mean_cov: float, mean_stability: float, failure_rate: float) -> float:
    return 0.6 * mean_stability + 0.4 * _coverage_closeness(mean_cov, 0.6) - 0.2 * failure_rate


def _predict_primary_mask(ow: OpenWorldSAMWrapper, image_rgb: np.ndarray, prompt: str) -> np.ndarray | None:
    preds = ow.segment(image_rgb=image_rgb, prompt=prompt, max_instances=3, use_cache=True)
    if not preds:
        return None
    for p in preds:
        if int(p.mask.sum()) > 0:
            return (p.mask > 0).astype(np.uint8)
    return None


def _sample_images_for_word(
    word: PromptWord,
    dtd_map: dict[str, list[Path]],
    ptd_map: dict[str, list[Path]],
    n_images_per_class: int,
    rng: np.random.Generator,
) -> list[Path]:
    candidates: list[Path] = []

    keys = {
        _normalize_class_name(word.word),
        _normalize_class_name(word.canonical),
        _normalize_class_name(word.word).replace("-", ""),
        _normalize_class_name(word.canonical).replace("-", ""),
    }

    def match_keys(class_name: str) -> bool:
        c = _normalize_class_name(class_name)
        return c in keys or c.replace("-", "") in keys

    for cmap in [dtd_map, ptd_map]:
        for cname, paths in cmap.items():
            if not paths:
                continue
            if match_keys(cname):
                n = min(n_images_per_class, len(paths))
                idx = rng.choice(len(paths), size=n, replace=False)
                for i in idx.tolist():
                    candidates.append(paths[i])

    # If exact class match is unavailable (common for synonyms), sample by canonical keyword containment.
    if not candidates:
        canon = _normalize_class_name(word.canonical)
        for cmap in [dtd_map, ptd_map]:
            for cname, paths in cmap.items():
                c = _normalize_class_name(cname)
                if canon in c or c in canon:
                    n = min(max(1, n_images_per_class // 2), len(paths))
                    idx = rng.choice(len(paths), size=n, replace=False)
                    for i in idx.tolist():
                        candidates.append(paths[i])

    # deduplicate and keep deterministic order by path string
    uniq = sorted({str(p): p for p in candidates}.values(), key=lambda x: str(x))
    return uniq


def _stability_for_prompt_on_image(
    ow: OpenWorldSAMWrapper,
    image_rgb: np.ndarray,
    prompt: str,
    aug_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[float, float, bool]:
    """Return (coverage, stability_iou, failed)."""
    base_mask = _predict_primary_mask(ow, image_rgb, prompt)
    if base_mask is None:
        return 0.0, 0.0, True

    coverage = float(base_mask.mean())
    if coverage <= 1e-6:
        return 0.0, 0.0, True

    stabilities: list[float] = []

    if bool(aug_cfg.get("flips", True)):
        for fh, fv in [(True, False), (False, True)]:
            aug_img, rec = apply_flip(image_rgb, flip_h=fh, flip_v=fv)
            aug_mask = _predict_primary_mask(ow, aug_img, prompt)
            if aug_mask is None:
                stabilities.append(0.0)
            else:
                inv = invert_flip_mask(aug_mask, rec)
                stabilities.append(iou_binary(base_mask, inv))

    crop_rng = aug_cfg.get("crop_scale_range", [0.9, 1.0])
    if (
        isinstance(crop_rng, (list, tuple))
        and len(crop_rng) == 2
        and (float(crop_rng[0]) < 1.0 or float(crop_rng[1]) < 1.0)
    ):
        aug_img, rec = random_crop_resize(
            image=image_rgb,
            scale_low=float(crop_rng[0]),
            scale_high=float(crop_rng[1]),
            rng=rng,
        )
        aug_mask = _predict_primary_mask(ow, aug_img, prompt)
        if aug_mask is None:
            stabilities.append(0.0)
        else:
            inv = invert_crop_resize_mask(aug_mask, rec, target_hw=image_rgb.shape[:2])
            stabilities.append(iou_binary(base_mask, inv))

    cj = aug_cfg.get("color_jitter", [0.02, 0.02, 0.02, 0.01])
    if isinstance(cj, (list, tuple)) and len(cj) == 4 and any(float(v) > 0 for v in cj):
        aug_img = apply_color_jitter_small(
            image=image_rgb,
            jitter=(float(cj[0]), float(cj[1]), float(cj[2]), float(cj[3])),
            rng=rng,
        )
        aug_mask = _predict_primary_mask(ow, aug_img, prompt)
        if aug_mask is None:
            stabilities.append(0.0)
        else:
            stabilities.append(iou_binary(base_mask, aug_mask))

    stability = float(np.mean(stabilities)) if stabilities else 0.0
    return coverage, stability, False


def calibrate_prompt_bank(
    cfg: dict[str, Any],
    ow: OpenWorldSAMWrapper,
    dtd: DTDDataset,
    ptd: PTDDataset,
    out_report_dir: Path,
    out_cache_dir: Path,
    logger,
) -> dict[str, Any]:
    if not ow.available:
        raise RuntimeError(
            "OpenWorldSAM is not available, cannot calibrate prompt bank. "
            f"Details: {ow.init_message}"
        )

    p_cfg = cfg["prompt_bank"]
    c_cfg = cfg["calibration"]
    s_cfg = c_cfg["scoring"]

    words = build_prompt_words(
        use_dtd_terms=bool(p_cfg.get("use_dtd_terms", True)),
        use_ptd_terms=bool(p_cfg.get("use_ptd_terms", True)),
        include_synonyms=bool(p_cfg.get("include_synonyms", True)),
        min_word_chars=int(p_cfg.get("min_word_chars", 3)),
    )
    templates: list[str] = list(p_cfg["templates"])

    dtd_map = {k.lower(): v for k, v in dtd.class_to_images().items()}
    ptd_map = {k.lower(): v for k, v in ptd.class_to_images().items()}

    rng = np.random.default_rng(int(cfg["runtime"]["seed"]))

    rows: list[dict[str, Any]] = []
    best_per_word: dict[str, TemplateStats] = {}

    logger.info("Calibrating %d prompt words with %d templates", len(words), len(templates))
    debug_cfg = c_cfg.get("debug", {})
    log_failures = bool(debug_cfg.get("log_failures", True))
    max_logged_failures = int(debug_cfg.get("max_logged_failures", 40))
    logged_failures = 0

    for w in tqdm(words, desc="calibrate_words"):
        sample_paths = _sample_images_for_word(
            word=w,
            dtd_map=dtd_map,
            ptd_map=ptd_map,
            n_images_per_class=int(c_cfg["n_images_per_class"]),
            rng=rng,
        )

        if not sample_paths:
            for t in templates:
                prompt = t.format(w=w.word)
                rows.append(
                    {
                        "word": w.word,
                        "canonical": w.canonical,
                        "source": w.source,
                        "template": t,
                        "prompt": prompt,
                        "num_images": 0,
                        "mean_coverage": 0.0,
                        "mean_stability_iou": 0.0,
                        "failure_rate": 1.0,
                        "combined_score": -1.0,
                        "keep": False,
                        "reason": "no_class_images",
                    }
                )
            continue

        best: TemplateStats | None = None
        for t in templates:
            prompt = t.format(w=w.word)

            cov_vals: list[float] = []
            stab_vals: list[float] = []
            fail = 0

            for ip in sample_paths:
                try:
                    img = read_image_rgb(ip)
                    cov, stab, failed = _stability_for_prompt_on_image(
                        ow=ow,
                        image_rgb=img,
                        prompt=prompt,
                        aug_cfg=c_cfg["augmentations"],
                        rng=rng,
                    )
                    cov_vals.append(cov)
                    stab_vals.append(stab)
                    if failed:
                        fail += 1
                        if log_failures and logged_failures < max_logged_failures:
                            logger.warning(
                                "Calibration mask failure: word=%s template=%s image=%s cov=%.4f stab=%.4f",
                                w.word,
                                t,
                                ip,
                                cov,
                                stab,
                            )
                            logged_failures += 1
                except Exception as exc:
                    cov_vals.append(0.0)
                    stab_vals.append(0.0)
                    fail += 1
                    if log_failures and logged_failures < max_logged_failures:
                        logger.warning(
                            "Calibration exception: word=%s template=%s image=%s error=%s",
                            w.word,
                            t,
                            ip,
                            repr(exc),
                        )
                        logged_failures += 1

            n = len(sample_paths)
            mean_cov = float(np.mean(cov_vals)) if cov_vals else 0.0
            mean_stab = float(np.mean(stab_vals)) if stab_vals else 0.0
            failure_rate = float(fail / max(1, n))

            combined = _combined_score(mean_cov, mean_stab, failure_rate)

            keep = (
                float(s_cfg["coverage_target_min"]) <= mean_cov <= float(s_cfg["coverage_target_max"])
                and mean_stab >= float(s_cfg["stability_iou_min"])
                and failure_rate <= float(s_cfg["failure_rate_max"])
            )
            reason = "pass" if keep else "threshold_fail"

            stat = TemplateStats(
                word=w.word,
                canonical=w.canonical,
                source=w.source,
                template=t,
                prompt=prompt,
                num_images=n,
                mean_coverage=mean_cov,
                mean_stability_iou=mean_stab,
                failure_rate=failure_rate,
                combined_score=combined,
                keep=keep,
                reason=reason,
            )

            rows.append(
                {
                    "word": stat.word,
                    "canonical": stat.canonical,
                    "source": stat.source,
                    "template": stat.template,
                    "prompt": stat.prompt,
                    "num_images": stat.num_images,
                    "mean_coverage": stat.mean_coverage,
                    "mean_stability_iou": stat.mean_stability_iou,
                    "failure_rate": stat.failure_rate,
                    "combined_score": stat.combined_score,
                    "keep": int(stat.keep),
                    "reason": stat.reason,
                }
            )

            if stat.keep:
                if best is None or stat.combined_score > best.combined_score:
                    best = stat

        if best is not None:
            key = f"{best.word}|{best.canonical}"
            if key not in best_per_word or best.combined_score > best_per_word[key].combined_score:
                best_per_word[key] = best

    # Keep top prompts by score
    bank = sorted(best_per_word.values(), key=lambda x: x.combined_score, reverse=True)
    max_bank = int(p_cfg["max_bank_size"])
    if max_bank > 0:
        bank = bank[:max_bank]

    bank_entries: list[dict[str, Any]] = []
    for rank, b in enumerate(bank, start=1):
        bank_entries.append(
            {
                "rank": rank,
                "word": b.word,
                "canonical": b.canonical,
                "source": b.source,
                "template": b.template,
                "prompt": b.prompt,
                "combined_score": b.combined_score,
                "mean_coverage": b.mean_coverage,
                "mean_stability_iou": b.mean_stability_iou,
                "failure_rate": b.failure_rate,
                "num_images": b.num_images,
            }
        )

    report_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "num_candidates": len(rows),
        "num_bank_entries": len(bank_entries),
        "openworldsam_backend": ow.backend,
        "openworldsam_init_message": ow.init_message,
        "bank": bank_entries,
    }

    ensure_dir(out_report_dir)
    ensure_dir(out_cache_dir)

    report_csv = out_report_dir / "calibration_report.csv"
    bank_json = out_cache_dir / "prompt_bank.json"
    summary_json = out_report_dir / "calibration_summary.json"

    write_csv(report_csv, rows)
    save_json(bank_json, report_payload)
    save_json(summary_json, {
        "num_candidates": len(rows),
        "num_bank_entries": len(bank_entries),
        "report_csv": str(report_csv),
        "prompt_bank_json": str(bank_json),
    })

    logger.info("Calibration done: candidates=%d bank=%d", len(rows), len(bank_entries))
    logger.info("Saved prompt bank: %s", bank_json)

    return {
        "report_csv": str(report_csv),
        "prompt_bank_json": str(bank_json),
        "summary_json": str(summary_json),
        "num_candidates": len(rows),
        "num_bank_entries": len(bank_entries),
    }
