#!/usr/bin/env python3
"""THE single RWTD scoring function for every mIoU/ARI number in the paper.

One rule, one implementation, one artifact. Every RWTD result -- frozen-feature
diagnostics, ground-truth-aided availability ceilings, fixed automatic controls, the
learned readout, and the two external comparators -- is scored here by `score_method()`.

Scoring rule (unchanged from the evaluation released with TextureSAM):
    each annotated region is compared against every predicted mask that overlaps it, and
    the region's score is the mean IoU / mean adjusted Rand index over those masks.
    Implemented by calling the released `eval_no_agg_masks.calculate_metrics_per_gt`.

Two things are made uniform across every experiment:
    1. Fixed denominator -- all 253 images and all 506 annotated regions enter every
       average; a region with no overlapping prediction contributes 0.
    2. Explicit partition serialization -- a method whose defined output is a binary
       partition is represented by both regions (saved mask and its exact complement),
       not by the single side the file format stores.

Ground-truth privilege affects only how a row is *interpreted*, never how it is scored:
oracle rows use ground truth to CONSTRUCT/SELECT their prediction, then go through the
identical scoring function as everything else.

Usage:
    python scripts/eval_rwtd_unified.py                       # write beside artifact/results/
    python scripts/eval_rwtd_unified.py --output <dir>        # write into the official package
"""
from __future__ import annotations
import argparse, csv, json, re, sys
from pathlib import Path
import numpy as np, cv2

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT/"ArchiTexture_NeurIPS_ED_submission_20260502/TextureSAM_upstream_20260303"
sys.path.insert(0, str(UPSTREAM))
import eval_no_agg_masks as released  # noqa: E402

GT_DIR = UPSTREAM/"Kaust256"/"labeles"
PSR = ROOT/"ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route"
FEAT = ROOT/"artifact/results/feature_probe_masks"
OUT = ROOT/"artifact/results"
MASK_RE = re.compile(r"mask_(\d+)_(\d+)\.png")
SEED, DRAWS = 0, 20000

# (row, analysis, output_type, gt_used_to_build_prediction, folder)
#   output_type: "partition" (mask + complement) | "mask_set" (as emitted)
REGISTRY = [
 # --- frozen-feature clustering diagnostic -------------------------------------------
 ("SAM2.1-small",      "feature", "partition", False, FEAT/"sam2_1-small"),
 ("DINOv3-ViT-S/16",   "feature", "partition", False, FEAT/"dinov3"),
 ("SAM2.1-large",      "feature", "partition", False, FEAT/"sam2_1-large"),
 ("Mask2Former-Swin-S","feature", "partition", False, FEAT/"mask2former"),
 ("DINOv2-small",      "feature", "partition", False, FEAT/"dinov2"),
 ("CLIP ViT-B/32",     "feature", "partition", False, FEAT/"clip"),
 ("RGB/Lab/Gabor",     "feature", "partition", False, FEAT/"rgb-lab-gabor"),
 ("Random features",   "feature", "partition", False, FEAT/"random"),
 # --- ground-truth-aided availability ceilings ----------------------------------------
 ("Best single proposal",        "availability", "partition", True,
  PSR/"reports/reviewer_oracles_rwtd_full256/single_proposal_oracle/official_export_common253"),
 ("Best grouped candidate",      "availability", "partition", True,
  PSR/"reports/reviewer_oracles_rwtd_full256/compatible_component_oracle/official_export_common253"),
 ("Best top-k union",            "availability", "partition", True,
  PSR/"reports/reviewer_oracles_rwtd_full256/topk_union_oracle/official_export_common253"),
 ("Best repair candidate",       "availability", "partition", True,
  PSR/"reports/reviewer_oracles_rwtd_full256/rescue_candidate_oracle/official_export_common253"),
 ("Best finite-family candidate","availability", "partition", True,
  PSR/"reports/reviewer_oracles_rwtd_full256/bank_upper_bound_oracle/official_export_common253"),
 # --- automatic methods ----------------------------------------------------------------
 ("Learned grouping with safe repair", "automatic", "partition", False,
  PSR/"reports/release_swinb_full256_audit/official_export_common253"),
 ("Learned grouping, no repair", "automatic", "partition", False,
  PSR/"reports/reviewer_oracles_rwtd_full256/core_v9/official_export_common253"),
 ("Learned one-proposal selector", "automatic", "partition", False,
  PSR/"reports/final_round_learned_single_selector_rwtd/official_export_common253"),
 ("Medoid single proposal", "automatic", "partition", False,
  PSR/"reports/reviewer_generic_bank_baselines_rwtd/proposal_medoid_single/official_export_common253"),
 ("Agglomerative grouping", "automatic", "partition", False,
  PSR/"reports/reviewer_generic_bank_baselines_rwtd/agglomerative_bipartition/official_export_common253"),
 ("Spectral bipartition", "automatic", "partition", False,
  PSR/"reports/reviewer_generic_bank_baselines_rwtd/spectral_bipartition/official_export_common253"),
 ("Greedy similarity merge", "automatic", "partition", False,
  PSR/"reports/reviewer_generic_bank_baselines_rwtd/greedy_similarity_merge/official_export_common253"),
 ("Affinity-threshold connected components", "automatic", "partition", False,
  PSR/"reports/reviewer_generic_bank_baselines_rwtd/affinity_threshold_cc/official_export_common253"),
 ("TextureSAM public checkpoint", "automatic", "mask_set", False,
  PSR/"reports/repro_upstream_eval/official_0p3_masks"),
 ("Default SAM2.1-small", "automatic", "mask_set", False,
  PSR/"experiments/sam2_original_baselines_20260313/rwtd/masks"),
]


def population_253() -> set[int]:
    d = PSR/"reports/repro_upstream_eval/official_0p3_masks"
    return {int(m.group(2)) for f in d.iterdir() if (m := MASK_RE.match(f.name))}


def load_gt(keep: set[int]) -> dict:
    gt = {k: v for k, v in released.load_gt_masks_as_instances(str(GT_DIR)).items() if int(k) in keep}
    for name, regions in gt.items():
        assert len(regions) == 2
        assert np.logical_or.reduce([m for _, m in regions]).all()
        assert not np.logical_and(regions[0][1], regions[1][1]).any()
    return gt


def load_masks(folder: Path, keep: set[int]) -> dict[int, list[np.ndarray]]:
    by: dict[int, list[np.ndarray]] = {}
    for f in folder.iterdir():
        m = MASK_RE.match(f.name)
        if not m or int(m.group(2)) not in keep:
            continue
        arr = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if arr is not None:
            by.setdefault(int(m.group(2)), []).append(arr == 255)
    return by


def serialize_partition(by: dict[int, list[np.ndarray]]) -> dict[int, list[np.ndarray]]:
    out = {}
    for i, masks in by.items():
        assert len(masks) == 1, f"image {i}: partition method must save one mask, got {len(masks)}"
        a = masks[0]; b = np.logical_not(a)
        assert not np.logical_and(a, b).any() and np.logical_or(a, b).all()
        assert a.sum() + b.sum() == a.size
        out[i] = [a, b]
    return out


def score_method(folder: Path, output_type: str, gt: dict, keep: set[int]) -> list[dict]:
    """THE scoring function. Returns one row per annotated region of `gt`.

    Dataset-agnostic: the population and its region count are whatever `gt` and `keep`
    define. For RWTD that is 253 images / 506 regions, asserted by the caller in main().
    The scoring rule itself is unchanged and is never parameterized by dataset.
    """
    fed = load_masks(folder, keep)
    if output_type == "partition":
        fed = serialize_partition(fed)
    per_region, _, _ = released.calculate_metrics_per_gt(fed, gt)
    rows = []
    for image_name, regions in gt.items():
        iid = int(image_name)
        for gt_id, _ in regions:
            e = per_region.get((iid, gt_id))
            if e is None or not e["all_iou"]:
                rows.append({"image_id": iid, "gt_label": int(gt_id), "eligible": 0, "miou": 0.0, "ari": 0.0})
            else:
                rows.append({"image_id": iid, "gt_label": int(gt_id), "eligible": 1,
                             "miou": float(e["average_iou"]), "ari": float(e["average_rand_index"])})
    rows.sort(key=lambda r: (r["image_id"], r["gt_label"]))
    assert len(rows) == sum(len(v) for v in gt.values())
    return rows


def paired(a, b, seed=SEED, draws=DRAWS) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float); n = d.size
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, n, size=(draws, n))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rng2 = np.random.default_rng(seed + 1)
    null = (d * rng2.choice(np.array([-1.0, 1.0]), size=(draws, n))).mean(1)
    obs = float(d.mean())
    return {"n": int(n), "mean_diff": obs, "ci_lo": float(lo), "ci_hi": float(hi),
            "p_permutation": float((np.abs(null) >= abs(obs) - 1e-15).sum() + 1) / (draws + 1),
            "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "losses": int((d < 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description="Canonical RWTD scorer for all 23 experiments.")
    ap.add_argument("--output", type=Path, default=OUT,
                    help="directory for the result files (default: artifact/results)")
    args = ap.parse_args()
    out_dir = args.output; out_dir.mkdir(parents=True, exist_ok=True)

    keep = population_253(); gt = load_gt(keep)
    assert len(gt) == 253 and sum(len(v) for v in gt.values()) == 506
    print(f"images={len(gt)}  regions={sum(len(v) for v in gt.values())}\n")

    per, summary = {}, []
    for row, analysis, otype, gt_used, folder in REGISTRY:
        if not folder.exists():
            print(f"  MISSING {row}"); continue
        rows = score_method(folder, otype, gt, keep)
        per[row] = rows
        elig = sum(r["eligible"] for r in rows)
        summary.append({"experiment": row, "analysis": analysis, "output_type": otype,
                        "gt_used_to_build_prediction": "yes" if gt_used else "no",
                        "n_images": 253, "n_gt_regions": 506,
                        "n_regions_with_eligible_prediction": elig,
                        "miou": float(np.mean([r["miou"] for r in rows])),
                        "ari": float(np.mean([r["ari"] for r in rows])),
                        "prediction_artifact": str(folder.relative_to(ROOT))})
        s = summary[-1]
        print(f"  [{analysis:12s}] {row:40s} {elig:3d}/506  mIoU {s['miou']:.6f}  ARI {s['ari']:.6f}")

    with open(out_dir/"rwtd_all_experiments_unified.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)

    names = list(per)
    with open(out_dir/"rwtd_all_experiments_unified_per_region.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "gt_label"] + [f"{n}::{m}" for n in names for m in ("eligible", "miou", "ari")])
        for i in range(506):
            base = per[names[0]][i]; out = [base["image_id"], base["gt_label"]]
            for n in names:
                r = per[n][i]
                assert (r["image_id"], r["gt_label"]) == (base["image_id"], base["gt_label"])
                out += [r["eligible"], f"{r['miou']:.10f}", f"{r['ari']:.10f}"]
            w.writerow(out)

    def vec(n, k): return np.array([r[k] for r in per[n]])
    ours = "Learned grouping with safe repair"
    stats = {"seed": SEED, "draws": DRAWS, "n_regions": 506, "comparisons": {}}
    for comp in ("TextureSAM public checkpoint", "Default SAM2.1-small", "Learned grouping, no repair"):
        for metric in ("miou", "ari"):
            stats["comparisons"][f"{ours} minus {comp} [{metric}]"] = paired(vec(ours, metric), vec(comp, metric))
    (out_dir/"rwtd_all_experiments_unified_paired.json").write_text(json.dumps(stats, indent=2)+"\n")
    print()
    for k, v in stats["comparisons"].items():
        print(f"  {k:72s} d={v['mean_diff']:+.6f} CI[{v['ci_lo']:+.6f},{v['ci_hi']:+.6f}] p={v['p_permutation']:.5f}")


if __name__ == "__main__":
    main()
