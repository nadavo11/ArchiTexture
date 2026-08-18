#!/usr/bin/env python3
"""Score every FPN level/fusion arm with the canonical RWTD scorer.

Exports the retained FPN label maps as binary masks, then scores all 11 arms through
`scripts/eval_rwtd_unified.py::score_method` on the same 253 images and 506 annotated
regions used by the official package. Each arm is a binary partition, so it is serialized
as mask + exact complement. No re-clustering, no retraining, no tuning.

Usage:  python scripts/eval_fpn_unified.py
"""
from __future__ import annotations
import csv, json, subprocess, sys
from pathlib import Path
import numpy as np, cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
sys.path.insert(0, str(ROOT/"scripts/feature_clustering/src"))
from eval_rwtd_unified import (population_253, load_gt, score_method, paired, SEED, DRAWS)  # noqa: E402
from rwtd_sam3.models.sam3_coarse_vs_fine_scale_probe import upsample_label_map_to_image  # noqa: E402

NPZ = ROOT/"results/feature_protocol_recovery/fpn_ablation/label_maps/label_maps_64_and_native.npz"
EXPORT = ROOT/"artifact/results/fpn_unified_masks"
OUT = ROOT/"artifact/results/official_rwtd_unified"

ARMS = [
    ("A0", "fpn_0, native 256x256",      "single-level"),
    ("A1", "fpn_1, native 128x128",      "single-level"),
    ("A2", "fpn_2, native 64x64",        "single-level"),
    ("B0", "fpn_0, matched to 64x64",    "single-level"),
    ("B1", "fpn_1, matched to 64x64",    "single-level"),
    ("B2", "fpn_2, matched to 64x64",    "single-level"),
    ("C01", "fpn_0 + fpn_1 concat @64",  "fusion"),
    ("C02", "fpn_0 + fpn_2 concat @64",  "fusion"),
    ("C12", "fpn_1 + fpn_2 concat @64",  "fusion"),
    ("C012", "fpn_0 + fpn_1 + fpn_2 concat @64", "fusion"),
    ("E012", "late consensus of all three @64",  "fusion"),
]

def export_masks(keep):
    z = np.load(NPZ)
    for arm, _, _ in ARMS:
        d = EXPORT/arm; d.mkdir(parents=True, exist_ok=True)
        n = 0
        for i in sorted(keep):
            lab = z[f"{i}__{arm}"]
            assert set(np.unique(lab).tolist()) <= {0, 1}
            # same nearest-neighbour upscale the probe uses; cluster grid -> image resolution
            full = upsample_label_map_to_image(lab, image_size=(256, 256))
            assert full.shape == (256, 256)
            cv2.imwrite(str(d/f"mask_0_{i}.png"), (full == 0).astype(np.uint8)*255)
            n += 1
        assert n == 253, f"{arm}: exported {n}"
    return z

def main():
    commit = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    keep = population_253(); gt = load_gt(keep)
    assert len(gt) == 253 and sum(len(v) for v in gt.values()) == 506
    export_masks(keep)

    per, rows = {}, []
    for arm, desc, kind in ARMS:
        folder = EXPORT/arm
        r = score_method(folder, "partition", gt, keep)
        per[arm] = r
        elig = sum(x["eligible"] for x in r)
        rows.append({"arm": arm, "representation": desc, "kind": kind,
                     "output_type": "binary partition (mask + complement)",
                     "n_images": 253, "n_gt_regions": 506,
                     "n_regions_with_eligible_prediction": elig,
                     "all_506_regions_in_aggregate": "yes",
                     "ari": float(np.mean([x["ari"] for x in r])),
                     "miou": float(np.mean([x["miou"] for x in r])),
                     "prediction_artifact": str(folder.relative_to(ROOT)),
                     "label_map_source": str(NPZ.relative_to(ROOT)),
                     "scorer": "scripts/eval_rwtd_unified.py::score_method",
                     "commit": commit})
        print(f"  {arm:5s} {desc:32s} {elig:3d}/506  ARI {rows[-1]['ari']:.6f}  mIoU {rows[-1]['miou']:.6f}")

    # A2 vs B2 identity
    a2 = np.array([x["ari"] for x in per["A2"]]); b2 = np.array([x["ari"] for x in per["B2"]])
    a2m = np.array([x["miou"] for x in per["A2"]]); b2m = np.array([x["miou"] for x in per["B2"]])
    identity = bool(np.array_equal(a2, b2) and np.array_equal(a2m, b2m))
    print(f"\n  fpn_2 native == matched (identity): {identity}")

    with open(OUT/"fpn_unified_levels_and_fusion.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def vec(a,k): return np.array([x[k] for x in per[a]])
    comps = [("fpn_1 - fpn_2, native","A1","A2"), ("fpn_1 - fpn_2, matched","B1","B2"),
             ("fpn_0 - fpn_2, native","A0","A2"), ("fpn_0 - fpn_2, matched","B0","B2"),
             ("C12 - fpn_2","C12","B2")]
    stats = {"seed": SEED, "draws": DRAWS, "n_regions": 506,
             "unit": "annotated ground-truth region",
             "test": "paired bootstrap percentile CI + paired sign-flip permutation",
             "commit": commit, "comparisons": {}}
    for label, x, y in comps:
        for metric in ("ari","miou"):
            stats["comparisons"][f"{label} [{metric}]"] = paired(vec(x,metric), vec(y,metric))
    (OUT/"fpn_unified_paired_statistics.json").write_text(json.dumps(stats, indent=2)+"\n")
    print()
    for k,v in stats["comparisons"].items():
        print(f"  {k:32s} d={v['mean_diff']:+.6f} CI[{v['ci_lo']:+.6f},{v['ci_hi']:+.6f}] "
              f"p={v['p_permutation']:.5f} W/T/L={v['wins']}/{v['ties']}/{v['losses']}")

    # per-image aggregation = mean over the image's two annotated-region rows
    perimg = {}
    for arm in per:
        d = {}
        for x in per[arm]: d.setdefault(x["image_id"], []).append(x)
        perimg[arm] = {i: {"ari": float(np.mean([y["ari"] for y in v])),
                           "miou": float(np.mean([y["miou"] for y in v]))} for i,v in d.items()}
    with open(OUT/"fpn_unified_per_image.csv","w",newline="") as f:
        w = csv.writer(f); w.writerow(["image_id"]+[f"{a}::{m}" for a,_,_ in ARMS for m in ("ari","miou")])
        for i in sorted(perimg["A2"]):
            w.writerow([i]+[f"{perimg[a][i][m]:.10f}" for a,_,_ in ARMS for m in ("ari","miou")])
    json.dump({"per_image_aggregation":"mean over the image's two annotated-region rows",
               "fpn2_native_equals_matched": identity},
              open(OUT/"fpn_unified_meta.json","w"), indent=2)
    return perimg

if __name__ == "__main__":
    pi = main()
    print("\n=== image 319 counterexample check (per-image, unified) ===")
    for arm in ("A0","B0","A2","B2"):
        print(f"  {arm}: ARI {pi[arm][319]['ari']:.4f}  mIoU {pi[arm][319]['miou']:.4f}")
