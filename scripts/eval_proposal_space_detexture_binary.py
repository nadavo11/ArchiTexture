#!/usr/bin/env python3
"""Proposal-space ArchiTexture eval on DeTexture ADE20K binary crops.

Generates SAM auto-masks for each crop, runs the PTD-v8 consolidator to
select the best binary partition, and scores against GT mask_a / mask_b
using permutation-invariant binary metrics (mIoU, ARI).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FC_SRC = ROOT / "scripts" / "feature_clustering" / "src"
if str(FC_SRC) not in sys.path:
    sys.path.insert(0, str(FC_SRC))

from texturesam_v2.consolidator import ConsolidationConfig, TextureSAMV2Consolidator
from rwtd_sam3.models.sam2_runner import Sam2BaselineRunner
from texturesam_v2.merge import MergeConfig
from rwtd_sam3.data.detexture_binary import iter_detexture_binary_samples, load_detexture_binary_overview
from rwtd_sam3.eval.metrics import compute_binary_metrics

ARTIFACTS = ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502" / "proposal-space-route" / "artifacts"
DEFAULT_V3_BUNDLE = ARTIFACTS / "ptd_v3_graph_bundle_sanitized.pkl"
DEFAULT_V8_BUNDLE = ROOT / "outputs" / "ptd_v8_paper_thresholds.pkl"
DEFAULT_PTD_CKPT = ARTIFACTS / "ptd_convnext_tiny.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True,
                   help="DeTexture ADE20K root (containing assets/crops + assets/masks).")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--learned-bundle", type=Path, default=DEFAULT_V8_BUNDLE,
                   help="PTD learned merge scorer bundle (default: paper-threshold v8).")
    p.add_argument("--ptd-checkpoint", type=Path, default=DEFAULT_PTD_CKPT,
                   help="PTD ConvNeXt-tiny encoder checkpoint for hybrid_ptd descriptor mode.")
    p.add_argument("--model-id", default="facebook/sam2.1-hiera-small",
                   help="HuggingFace SAM2 model ID for auto-mask generation.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--save-visuals", action="store_true")
    return p.parse_args()


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float((a & b).sum())
    union = float((a | b).sum())
    return inter / union if union > 0 else 1.0


def _ari_binary(pred: np.ndarray, gt_a: np.ndarray, gt_b: np.ndarray) -> float:
    """Permutation-invariant ARI for a binary pred vs (gt_a, gt_b) partition."""
    from sklearn.metrics import adjusted_rand_score
    h, w = pred.shape
    pred_flat = pred.astype(np.int32).ravel()
    gt_flat = gt_a.astype(np.int32).ravel()
    return float(adjusted_rand_score(gt_flat, pred_flat))


def _score_assignment(pred: np.ndarray, gt_a: np.ndarray, gt_b: np.ndarray) -> dict[str, float]:
    """Best permutation-invariant mIoU/ARI for a binary pred vs GT pair."""
    pred_b = ~pred.astype(bool)
    # assignment A: pred→a, pred_b→b
    iou_a1 = _iou(pred.astype(bool), gt_a.astype(bool))
    iou_b1 = _iou(pred_b, gt_b.astype(bool))
    miou_1 = (iou_a1 + iou_b1) / 2
    # assignment B: pred→b, pred_b→a
    iou_a2 = _iou(pred_b, gt_a.astype(bool))
    iou_b2 = _iou(pred.astype(bool), gt_b.astype(bool))
    miou_2 = (iou_a2 + iou_b2) / 2

    best_pred = pred if miou_1 >= miou_2 else pred_b.astype(np.uint8)
    gt_label = gt_a.astype(np.int32)
    pred_label = best_pred.astype(np.int32)

    from sklearn.metrics import adjusted_rand_score
    ari = float(adjusted_rand_score(gt_label.ravel(), pred_label.ravel()))
    return {"miou": max(miou_1, miou_2), "ari": ari}


def _generate_sam_automasks(image_pil: Image.Image, model_id: str, device: str) -> list[np.ndarray]:
    from transformers import pipeline as hf_pipeline
    gen = hf_pipeline(
        "mask-generation",
        model=model_id,
        device=0 if device == "cuda" else -1,
    )
    outputs = gen(image_pil, points_per_crop=32, stability_score_thresh=0.92)
    masks = []
    for item in outputs["masks"]:
        m = np.asarray(item, dtype=np.uint8)
        if m.shape == (image_pil.height, image_pil.width) and m.sum() >= 32:
            masks.append(m)
    return masks


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_visuals:
        (args.output_dir / "visuals").mkdir(exist_ok=True)

    cfg = ConsolidationConfig(
        min_area=32,
        close_kernel=5,
        keep_largest_component=False,
        hole_area_threshold=64,
        descriptor_mode="hybrid_ptd",
        ptd_checkpoint=args.ptd_checkpoint,
        ptd_device=args.device,
        learned_bundle=args.learned_bundle,
        objective_lambda=0.40,
        objective_mu=0.15,
        merge=MergeConfig(
            adjacency_dilation=3,
            merge_threshold=0.50,
            w_texture=0.65,
            w_boundary=0.30,
            w_hetero=0.20,
        ),
    )
    print("Loading consolidator…", flush=True)
    consolidator = TextureSAMV2Consolidator(cfg)

    overview = load_detexture_binary_overview(args.dataset_root)
    print(f"Dataset: {overview.num_examples} crops at {overview.dataset_root}", flush=True)

    print("Loading SAM2 auto-mask runner…", flush=True)
    sam_runner = Sam2BaselineRunner(model_id=args.model_id, device=args.device)

    def get_masks(image_pil: Image.Image) -> list[np.ndarray]:
        preds = sam_runner.generate_masks(image_pil, variant="sam2")
        return [p.segmentation.astype(np.uint8) for p in preds if p.area >= 32]

    rows: list[dict] = []
    n = args.limit or overview.num_examples
    for sample in tqdm(iter_detexture_binary_samples(args.dataset_root), total=n, desc="eval"):
        if args.limit and sample.index >= args.limit:
            break
        image_np = np.asarray(sample.image)
        proposals = get_masks(sample.image)
        if not proposals:
            row = {
                "index": sample.index,
                "crop_name": sample.crop_name,
                "num_proposals": 0,
                "miou": 0.0,
                "ari": 0.0,
                "failure": "no_proposals",
            }
            rows.append(row)
            continue

        pred, dbg = consolidator(image_np, proposals)
        scores = _score_assignment(pred.astype(bool), sample.texture_a_mask, sample.texture_b_mask)
        row = {
            "index": sample.index,
            "crop_name": sample.crop_name,
            "num_proposals": len(proposals),
            "miou": round(scores["miou"], 6),
            "ari": round(scores["ari"], 6),
            "failure": "",
        }
        rows.append(row)

        if args.save_visuals:
            _save_panel(
                args.output_dir / "visuals" / f"{sample.crop_name}.png",
                sample.image,
                pred,
                sample.texture_a_mask,
                sample.texture_b_mask,
            )

    valid = [r for r in rows if not r["failure"]]
    summary = {
        "variant": "proposal_space_ptd_v8_paper_hybrid_ptd_sam2_1_small_automask",
        "dataset": "detexture_ade20k_binary",
        "dataset_root": str(args.dataset_root),
        "num_total": len(rows),
        "num_valid": len(valid),
        "num_failures": len(rows) - len(valid),
        "mean_miou": round(mean(r["miou"] for r in valid), 6) if valid else 0.0,
        "mean_ari": round(mean(r["ari"] for r in valid), 6) if valid else 0.0,
        "mean_num_proposals": round(mean(r["num_proposals"] for r in rows), 1),
    }

    with (args.output_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    fieldnames = ["index", "crop_name", "num_proposals", "miou", "ari", "failure"]
    with (args.output_dir / "per_sample_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'='*50}")
    print(f"Proposal-space ArchiTexture — DeTexture binary")
    print(f"  n={summary['num_valid']}/{summary['num_total']}  failures={summary['num_failures']}")
    print(f"  mIoU : {summary['mean_miou']:.4f}")
    print(f"  ARI  : {summary['mean_ari']:.4f}")
    print(f"  avg proposals/image: {summary['mean_num_proposals']}")
    print(f"Results → {args.output_dir}")


def _save_panel(path: Path, image_pil: Image.Image, pred: np.ndarray,
                gt_a: np.ndarray, gt_b: np.ndarray) -> None:
    import PIL.ImageDraw
    w, h = image_pil.size
    panel = Image.new("RGB", (w * 3, h))
    panel.paste(image_pil, (0, 0))
    # GT overlay (green=A, red=B)
    gt_vis = image_pil.copy().convert("RGBA")
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = PIL.ImageDraw.Draw(ov)
    for y in range(h):
        for x in range(w):
            if gt_a[y, x]:
                ov.putpixel((x, y), (0, 200, 0, 100))
            elif gt_b[y, x]:
                ov.putpixel((x, y), (200, 0, 0, 100))
    gt_vis = Image.alpha_composite(gt_vis, ov).convert("RGB")
    panel.paste(gt_vis, (w, 0))
    # Pred overlay (green=pred, red=complement)
    pred_vis = image_pil.copy().convert("RGBA")
    ov2 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for y in range(h):
        for x in range(w):
            if pred[y, x]:
                ov2.putpixel((x, y), (0, 200, 0, 100))
            else:
                ov2.putpixel((x, y), (200, 0, 0, 100))
    pred_vis = Image.alpha_composite(pred_vis, ov2).convert("RGB")
    panel.paste(pred_vis, (w * 2, 0))
    panel.save(path)


if __name__ == "__main__":
    main()
