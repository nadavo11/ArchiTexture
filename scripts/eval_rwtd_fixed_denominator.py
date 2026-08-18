#!/usr/bin/env python3
"""SUPERSEDED SCRIPT — retained for audit reproduction only.

The current RWTD scorer is scripts/eval_rwtd_unified.py; official results live in
artifact/results/official_rwtd_unified/. This script writes into
artifact/results/archive_legacy_evaluators/ so its output cannot be mistaken for current.

Fixed-denominator RWTD evaluation.

This is the released TextureSAM evaluation with exactly one behavioural change.

The released ``eval_no_agg_masks.calculate_metrics_per_gt`` scores a ground-truth region
only when at least one predicted mask overlaps it, and otherwise removes that region from
the average. The denominator therefore depends on how much of the image a method happens
to cover, so two methods on the same images are divided by different counts.

The change here is confined to the aggregation step:

    released                                  fixed-denominator
    --------                                  ------------------
    if iou_list:                              # every region always counts
        total_iou += avg_iou                  total_iou += avg_iou      # 0.0 when empty
        total_rand_index += avg_rand_index    total_rand_index += avg_rand_index
        count += 1                            count += 1

    if image_number not in masks_by_image:    # the image's regions still count, at 0.0
        continue

Everything else is inherited unmodified from the upstream module and is called through it:
mask loading and the ``== 255`` threshold (``load_masks_from_folder``), ground-truth region
construction (``load_gt_masks_as_instances``), the eligibility test
(``np.logical_and(gt, pred).sum() > 0``), the IoU (``compute_iou``), and the ARI
(``compute_rand_index``). Per-region scores are read from the upstream function's own
``results`` dictionary, so the per-region numbers are literally the released ones.

No proposal matching, aggregation, best-mask search, or any other decision rule is added.

A region with no eligible prediction contributes 0.0 to both metrics. For IoU 0.0 is the
true minimum. For ARI 0.0 is the chance-agreement value rather than the minimum (ARI can be
negative), so it encodes "no information recovered", which is the intended reading of a
missed region.

Usage:
    python scripts/eval_rwtd_fixed_denominator.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502" / "TextureSAM_upstream_20260303"
sys.path.insert(0, str(UPSTREAM))

import eval_no_agg_masks as released  # noqa: E402  the released evaluator, unmodified

GT_DIR = UPSTREAM / "Kaust256" / "labeles"
PSR = ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502" / "proposal-space-route"
OUT = ROOT / "artifact" / "results" / "archive_legacy_evaluators"

SEED = 0
DRAWS = 20000

# Automatic methods only. Ground-truth-aided selections are deliberately excluded.
# Names are the manuscript's own row labels where one exists.
METHODS = [
    ("Default SAM2.1-small", "proposal_results.tex / sec 07",
     PSR / "experiments/sam2_original_baselines_20260313/rwtd/masks"),
    ("TextureSAM public checkpoint", "proposal_results.tex / sec 07",
     PSR / "reports/repro_upstream_eval/official_0p3_masks"),
    ("Learned grouping with safe repair", "proposal_results.tex",
     PSR / "reports/release_swinb_full256_audit/official_export_common253"),
    ("Learned grouping, no repair", "proposal_results.tex",
     PSR / "reports/reviewer_oracles_rwtd_full256/core_v9/official_export_common253"),
    ("Learned one-proposal selector", "proposal_results.tex",
     PSR / "reports/final_round_learned_single_selector_rwtd/official_export_common253"),
    ("Medoid single proposal", "proposal_results.tex",
     PSR / "reports/reviewer_generic_bank_baselines_rwtd/proposal_medoid_single/official_export_common253"),
    ("Agglomerative grouping", "proposal_results.tex",
     PSR / "reports/reviewer_generic_bank_baselines_rwtd/agglomerative_bipartition/official_export_common253"),
    ("Spectral bipartition", "not in main table",
     PSR / "reports/reviewer_generic_bank_baselines_rwtd/spectral_bipartition/official_export_common253"),
    ("Greedy similarity merge", "not in main table",
     PSR / "reports/reviewer_generic_bank_baselines_rwtd/greedy_similarity_merge/official_export_common253"),
    ("Affinity-threshold connected components", "not in main table",
     PSR / "reports/reviewer_generic_bank_baselines_rwtd/affinity_threshold_cc/official_export_common253"),
]


def population_253() -> set[int]:
    """The 253 image ids shared by every method, taken from the public comparator export."""
    folder = PSR / "reports/repro_upstream_eval/official_0p3_masks"
    ids = set()
    for name in folder.iterdir():
        m = released.re.match(r"mask_(\d+)_(\d+)\.png", name.name)
        if m:
            ids.add(int(m.group(2)))
    return ids


def gt_regions(keep_ids: set[int]) -> dict[str, list]:
    """Ground-truth regions restricted to the shared image population."""
    gt = released.load_gt_masks_as_instances(str(GT_DIR))
    return {k: v for k, v in gt.items() if int(k) in keep_ids}


def score_fixed_denominator(pred_folder: Path, gt: dict, keep_ids: set[int]):
    """Released per-region scores, aggregated over every region instead of covered ones."""
    pred = released.load_masks_from_folder(str(pred_folder))
    pred = {k: v for k, v in pred.items() if k in keep_ids}

    # Delegate all per-region scoring to the released implementation.
    per_region, _, _ = released.calculate_metrics_per_gt(pred, gt)

    rows = []
    for image_name, regions in gt.items():
        image_id = int(image_name)
        for gt_id, _ in regions:
            entry = per_region.get((image_id, gt_id))
            if entry is None or not entry["all_iou"]:
                # No eligible prediction: the released code drops this region; we keep it at 0.
                rows.append({"image_id": image_id, "gt_label": int(gt_id), "eligible": 0,
                             "miou": 0.0, "ari": 0.0, "n_overlapping_masks": 0})
            else:
                rows.append({"image_id": image_id, "gt_label": int(gt_id), "eligible": 1,
                             "miou": float(entry["average_iou"]),
                             "ari": float(entry["average_rand_index"]),
                             "n_overlapping_masks": len(entry["all_iou"])})
    rows.sort(key=lambda r: (r["image_id"], r["gt_label"]))
    return rows


def paired(a: np.ndarray, b: np.ndarray, seed: int = SEED, draws: int = DRAWS) -> dict:
    """Paired bootstrap CI and sign-flip permutation p-value for a - b."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    n = diff.size
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, n, size=(draws, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rng2 = np.random.default_rng(seed + 1)
    null = (diff * rng2.choice(np.array([-1.0, 1.0]), size=(draws, n))).mean(axis=1)
    obs = float(diff.mean())
    p = float((np.abs(null) >= abs(obs) - 1e-15).sum() + 1) / (draws + 1)
    return {"n": int(n), "mean_diff": obs, "ci_lo": float(lo), "ci_hi": float(hi),
            "median_diff": float(np.median(diff)), "p_permutation": p,
            "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
            "losses": int((diff < 0).sum())}


def main() -> None:
    keep = population_253()
    gt = gt_regions(keep)
    n_regions = sum(len(v) for v in gt.values())
    print(f"images = {len(gt)}   gt regions = {n_regions}")
    assert len(gt) == 253, f"expected 253 images, got {len(gt)}"
    assert n_regions == 506, f"expected 506 gt regions, got {n_regions}"

    OUT.mkdir(parents=True, exist_ok=True)
    per_method, summary = {}, []
    for name, where, folder in METHODS:
        if not folder.exists():
            print(f"  MISSING {name}: {folder}")
            continue
        rows = score_fixed_denominator(folder, gt, keep)
        assert len(rows) == 506, f"{name}: {len(rows)} rows"
        per_method[name] = rows
        eligible = sum(r["eligible"] for r in rows)
        summary.append({
            "method": name, "reported_in": where,
            "n_images": 253, "n_gt_regions": 506,
            "n_regions_with_eligible_prediction": eligible,
            "coverage_fraction": round(eligible / 506, 6),
            "fixed_denominator_miou": float(np.mean([r["miou"] for r in rows])),
            "fixed_denominator_ari": float(np.mean([r["ari"] for r in rows])),
            "prediction_artifact": str(folder.relative_to(ROOT)),
        })
        s = summary[-1]
        print(f"  {name:42s} eligible {eligible:3d}/506  mIoU {s['fixed_denominator_miou']:.6f}"
              f"  ARI {s['fixed_denominator_ari']:.6f}")

    with open(OUT / "rwtd_unified_fixed_denominator.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # per-region matrix across methods
    names = list(per_method)
    with open(OUT / "rwtd_unified_fixed_denominator_per_region.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "gt_label"] +
                   [f"{n}::{m}" for n in names for m in ("eligible", "miou", "ari")])
        for i in range(506):
            base = per_method[names[0]][i]
            row = [base["image_id"], base["gt_label"]]
            for n in names:
                r = per_method[n][i]
                assert (r["image_id"], r["gt_label"]) == (base["image_id"], base["gt_label"])
                row += [r["eligible"], f"{r['miou']:.10f}", f"{r['ari']:.10f}"]
            w.writerow(row)

    stats = {"seed": SEED, "draws": DRAWS, "n_regions": 506, "comparisons": {}}
    def vec(n, k): return np.array([r[k] for r in per_method[n]])
    ours = "Learned grouping with safe repair"
    for comp in ("TextureSAM public checkpoint", "Default SAM2.1-small"):
        for metric in ("miou", "ari"):
            stats["comparisons"][f"{ours} minus {comp} [{metric}]"] = paired(vec(ours, metric), vec(comp, metric))
    stats["comparisons"]["TextureSAM public checkpoint minus Default SAM2.1-small [miou]"] = \
        paired(vec("TextureSAM public checkpoint", "miou"), vec("Default SAM2.1-small", "miou"))
    stats["comparisons"]["TextureSAM public checkpoint minus Default SAM2.1-small [ari]"] = \
        paired(vec("TextureSAM public checkpoint", "ari"), vec("Default SAM2.1-small", "ari"))
    with open(OUT / "rwtd_unified_fixed_denominator_paired.json", "w") as f:
        json.dump(stats, f, indent=2)
    print()
    for k, v in stats["comparisons"].items():
        print(f"  {k:70s} d={v['mean_diff']:+.6f} CI[{v['ci_lo']:+.6f},{v['ci_hi']:+.6f}] "
              f"p={v['p_permutation']:.5f} W/T/L={v['wins']}/{v['ties']}/{v['losses']}")


if __name__ == "__main__":
    main()
