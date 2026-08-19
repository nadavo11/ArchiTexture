#!/usr/bin/env python3
"""Score STLD with THE unified RWTD evaluator -- the same function object, not a copy.

`score_method` is imported directly from `scripts/eval_rwtd_unified.py`. There is no
second implementation of the metric anywhere in this file. The only STLD-specific inputs
are the population and the ground truth, both supplied by the dataset adapter.

Population: all 200 canonical STLD images, 400 annotated regions. A region with no
eligible prediction contributes 0, exactly as in the RWTD evaluation -- the fixed
denominator policy is unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/stld_zero_adaptation"))

# THE evaluator. Same module, same function, as every RWTD row in the manuscript.
from eval_rwtd_unified import score_method  # noqa: E402
from stld_adapter import (  # noqa: E402
    load_gt,
    population_ids,
    EXPECTED_N_IMAGES,
    EXPECTED_N_REGIONS,
)

FEAT = ROOT / "artifact/results/stld_zero_adaptation_audit/stld_feature_probe_masks"
PSR = ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route"

# (row, analysis, output_type, gt_used_to_build_prediction, folder)
REGISTRY = [
    # --- frozen-feature clustering diagnostic, run unchanged on STLD -----------------
    ("SAM2.1-small",        "feature", "partition", False, FEAT / "sam2_1-small"),
    ("DINOv3-ViT-S/16",     "feature", "partition", False, FEAT / "dinov3"),
    ("SAM2.1-large",        "feature", "partition", False, FEAT / "sam2_1-large"),
    ("Mask2Former-Swin-S",  "feature", "partition", False, FEAT / "mask2former"),
    ("DINOv2-small",        "feature", "partition", False, FEAT / "dinov2"),
    ("CLIP ViT-B/32",       "feature", "partition", False, FEAT / "clip"),
    ("RGB/Lab/Gabor",       "feature", "partition", False, FEAT / "rgb-lab-gabor"),
    ("Random features",     "feature", "partition", False, FEAT / "random"),
    # --- raw SAM baseline, same generation batch as the RWTD row ---------------------
    ("Default SAM2.1-small", "automatic", "mask_set", False,
     PSR / "experiments/sam2_original_baselines_20260313/stld/masks"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path,
                    default=ROOT / "artifact/results/stld_zero_adaptation_audit")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    keep = {int(i) for i in population_ids()}
    gt = load_gt()
    assert len(gt) == EXPECTED_N_IMAGES
    assert sum(len(v) for v in gt.values()) == EXPECTED_N_REGIONS
    print(f"images={len(gt)}  regions={sum(len(v) for v in gt.values())}\n")

    per, summary = {}, []
    for row, analysis, otype, gt_used, folder in REGISTRY:
        if not folder.exists():
            print(f"  MISSING {row}  ({folder})")
            continue
        rows = score_method(folder, otype, gt, keep)
        per[row] = rows
        elig = sum(r["eligible"] for r in rows)
        summary.append({
            "experiment": row, "analysis": analysis, "output_type": otype,
            "gt_used_to_build_prediction": "yes" if gt_used else "no",
            "n_images": EXPECTED_N_IMAGES, "n_gt_regions": EXPECTED_N_REGIONS,
            "n_regions_with_eligible_prediction": elig,
            "miou": float(np.mean([r["miou"] for r in rows])),
            "ari": float(np.mean([r["ari"] for r in rows])),
            "prediction_artifact": str(folder.relative_to(ROOT)),
        })
        s = summary[-1]
        print(f"  [{analysis:12s}] {row:24s} {elig:3d}/{EXPECTED_N_REGIONS}  "
              f"mIoU {s['miou']:.6f}  ARI {s['ari']:.6f}")

    with open(args.output / "stld_all_experiments_unified.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    names = list(per)
    with open(args.output / "stld_all_experiments_unified_per_region.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "gt_label"]
                   + [f"{n}::{m}" for n in names for m in ("eligible", "miou", "ari")])
        for i in range(EXPECTED_N_REGIONS):
            base = per[names[0]][i]
            out = [base["image_id"], base["gt_label"]]
            for n in names:
                r = per[n][i]
                assert (r["image_id"], r["gt_label"]) == (base["image_id"], base["gt_label"])
                out += [r["eligible"], f"{r['miou']:.10f}", f"{r['ari']:.10f}"]
            w.writerow(out)

    (args.output / "stld_scored_rows.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
