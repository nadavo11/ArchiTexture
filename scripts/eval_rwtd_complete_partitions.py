#!/usr/bin/env python3
"""SUPERSEDED SCRIPT — retained for audit reproduction only.

The current RWTD scorer is scripts/eval_rwtd_unified.py; official results live in
artifact/results/official_rwtd_unified/. This script writes into
artifact/results/archive_legacy_evaluators/ so its output cannot be mistaken for current.

Fixed-denominator RWTD evaluation with explicit binary-partition serialization.

Motivation
----------
Several automatic methods are *defined* as producing a binary partition of the image
(manuscript: ``\\hat{Y}_{auto} = R(x, P(x))`` with target ``Y in {0,1}^{HxW}``), and the
deployed runner writes exactly one binary array per image
(``write_binary_mask(out_masks / f"{image_id}.png", pred)``). The saved artifact therefore
contains only the positive side; the second region is implicit in the complement and is
never written to disk. Under a per-region evaluator that second region looks like a miss.

This script makes the already-defined second region explicit. For a binary-partition
method it evaluates ``{mask, ~mask}`` instead of ``{mask}``. Nothing else changes.

What is NOT done
----------------
No Hungarian or best-IoU matching, no ground-truth-guided label assignment, no proposal
aggregation, no candidate search, no post-hoc selection, no re-thresholding, no resizing.
The released evaluator's own eligibility logic (a predicted mask is scored against a region
iff it overlaps it) is preserved unchanged, and it is the released implementation that
computes every per-region IoU and ARI.

Multi-mask methods (default SAM, TextureSAM) emit an independent set of masks rather than
one binary partition, so no complement is synthesized for them. Doing so would invent
output semantics they do not have.

Valid pixel domain
------------------
RWTD ground truth is a complete two-label partition: every label map is 256x256 with
unique values exactly {0, 255} and exactly two classes. There is no ignore/invalid class,
so the complement is the exact logical negation over the full image domain.

Usage:
    python scripts/eval_rwtd_complete_partitions.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502" / "TextureSAM_upstream_20260303"
sys.path.insert(0, str(UPSTREAM))

import eval_no_agg_masks as released  # noqa: E402  released evaluator, unmodified

GT_DIR = UPSTREAM / "Kaust256" / "labeles"
PSR = ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502" / "proposal-space-route"
OUT = ROOT / "artifact" / "results" / "archive_legacy_evaluators"
SAMPLE_DIR = OUT / "complete_partition_samples"

SEED, DRAWS = 0, 20000

# output_type: "partition" = one side of a binary partition, complement implied by definition
#              "mask_set"  = independently emitted masks, no complement semantics
METHODS = [
    ("Default SAM2.1-small", "mask_set",
     PSR / "experiments/sam2_original_baselines_20260313/rwtd/masks"),
    ("TextureSAM public checkpoint", "mask_set",
     PSR / "reports/repro_upstream_eval/official_0p3_masks"),
    ("Learned grouping with safe repair", "partition",
     PSR / "reports/release_swinb_full256_audit/official_export_common253"),
    ("Learned grouping, no repair", "partition",
     PSR / "reports/reviewer_oracles_rwtd_full256/core_v9/official_export_common253"),
    ("Learned one-proposal selector", "partition",
     PSR / "reports/final_round_learned_single_selector_rwtd/official_export_common253"),
    ("Medoid single proposal", "partition",
     PSR / "reports/reviewer_generic_bank_baselines_rwtd/proposal_medoid_single/official_export_common253"),
    ("Agglomerative grouping", "partition",
     PSR / "reports/reviewer_generic_bank_baselines_rwtd/agglomerative_bipartition/official_export_common253"),
    ("Spectral bipartition", "partition",
     PSR / "reports/reviewer_generic_bank_baselines_rwtd/spectral_bipartition/official_export_common253"),
    ("Greedy similarity merge", "partition",
     PSR / "reports/reviewer_generic_bank_baselines_rwtd/greedy_similarity_merge/official_export_common253"),
    ("Affinity-threshold connected components", "partition",
     PSR / "reports/reviewer_generic_bank_baselines_rwtd/affinity_threshold_cc/official_export_common253"),
]

MASK_RE = re.compile(r"mask_(\d+)_(\d+)\.png")


def population_253() -> set[int]:
    folder = PSR / "reports/repro_upstream_eval/official_0p3_masks"
    return {int(m.group(2)) for f in folder.iterdir() if (m := MASK_RE.match(f.name))}


def gt_regions(keep_ids: set[int]) -> dict:
    gt = released.load_gt_masks_as_instances(str(GT_DIR))
    gt = {k: v for k, v in gt.items() if int(k) in keep_ids}
    # The complement is only exact if GT tiles the whole image with no ignore class.
    for name, regions in gt.items():
        assert len(regions) == 2, f"{name}: expected 2 GT regions, got {len(regions)}"
        union = np.logical_or.reduce([m for _, m in regions])
        assert union.all(), f"{name}: GT does not cover every pixel"
        assert not np.logical_and(regions[0][1], regions[1][1]).any(), f"{name}: GT regions overlap"
    return gt


def load_masks(folder: Path, keep_ids: set[int]) -> dict[int, list[np.ndarray]]:
    """Released loader semantics: same files, same `== 255` threshold."""
    by_image: dict[int, list[np.ndarray]] = {}
    for f in folder.iterdir():
        m = MASK_RE.match(f.name)
        if not m:
            continue
        image_id = int(m.group(2))
        if image_id not in keep_ids:
            continue
        arr = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            continue
        by_image.setdefault(image_id, []).append(arr == 255)
    return by_image


def complete_partition(by_image: dict[int, list[np.ndarray]]) -> dict[int, list[np.ndarray]]:
    """Serialize the implicit second region: {mask} -> {mask, ~mask}.

    No ground truth is read here. No orientation choice is made: both regions are handed to
    the evaluator and the labels remain arbitrary.
    """
    out: dict[int, list[np.ndarray]] = {}
    for image_id, masks in by_image.items():
        assert len(masks) == 1, (
            f"image {image_id}: a partition method must save exactly one mask, found {len(masks)}")
        region_a = masks[0]
        region_b = np.logical_not(region_a)
        # Validation: exactly two regions, disjoint, union covers the full domain.
        assert region_a.shape == region_b.shape
        assert not np.logical_and(region_a, region_b).any(), f"image {image_id}: regions overlap"
        assert np.logical_or(region_a, region_b).all(), f"image {image_id}: regions leave a gap"
        assert region_a.sum() + region_b.sum() == region_a.size, f"image {image_id}: area mismatch"
        out[image_id] = [region_a, region_b]
    return out


def score_fixed_denominator(by_image: dict[int, list[np.ndarray]], gt: dict) -> list[dict]:
    """Released per-region scoring; every one of the 506 regions enters the average."""
    per_region, _, _ = released.calculate_metrics_per_gt(by_image, gt)
    rows = []
    for image_name, regions in gt.items():
        image_id = int(image_name)
        for gt_id, _ in regions:
            e = per_region.get((image_id, gt_id))
            if e is None or not e["all_iou"]:
                rows.append({"image_id": image_id, "gt_label": int(gt_id), "eligible": 0,
                             "miou": 0.0, "ari": 0.0})
            else:
                rows.append({"image_id": image_id, "gt_label": int(gt_id), "eligible": 1,
                             "miou": float(e["average_iou"]), "ari": float(e["average_rand_index"])})
    rows.sort(key=lambda r: (r["image_id"], r["gt_label"]))
    return rows


def paired(a, b, seed=SEED, draws=DRAWS) -> dict:
    diff = np.asarray(a, float) - np.asarray(b, float)
    n = diff.size
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, n, size=(draws, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rng2 = np.random.default_rng(seed + 1)
    null = (diff * rng2.choice(np.array([-1.0, 1.0]), size=(draws, n))).mean(axis=1)
    obs = float(diff.mean())
    return {"n": int(n), "mean_diff": obs, "ci_lo": float(lo), "ci_hi": float(hi),
            "median_diff": float(np.median(diff)),
            "p_permutation": float((np.abs(null) >= abs(obs) - 1e-15).sum() + 1) / (draws + 1),
            "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
            "losses": int((diff < 0).sum())}


def dump_samples(name: str, original: dict, completed: dict, ids: list[int]) -> None:
    """Bitwise + visual evidence that mask and complement form the intended partition."""
    d = SAMPLE_DIR / name.replace(" ", "_").replace(",", "")
    d.mkdir(parents=True, exist_ok=True)
    for i in ids:
        a, b = completed[i]
        assert np.array_equal(a, original[i][0]), f"region A altered for image {i}"
        assert np.array_equal(b, ~original[i][0]), f"region B is not the exact complement for {i}"
        cv2.imwrite(str(d / f"{i}_region_a.png"), (a * 255).astype(np.uint8))
        cv2.imwrite(str(d / f"{i}_region_b_complement.png"), (b * 255).astype(np.uint8))
        cv2.imwrite(str(d / f"{i}_union_check.png"), (np.logical_or(a, b) * 255).astype(np.uint8))


def main() -> None:
    keep = population_253()
    gt = gt_regions(keep)
    n_regions = sum(len(v) for v in gt.values())
    print(f"images = {len(gt)}   gt regions = {n_regions}")
    assert len(gt) == 253 and n_regions == 506

    OUT.mkdir(parents=True, exist_ok=True)
    per_method, summary = {}, []
    sampled = False
    for name, otype, folder in METHODS:
        if not folder.exists():
            print(f"  MISSING {name}"); continue
        raw = load_masks(folder, keep)
        if otype == "partition":
            fed = complete_partition(raw)
            n_pred = 2
        else:
            fed = raw
            n_pred = None
        rows = score_fixed_denominator(fed, gt)
        assert len(rows) == 506
        per_method[name] = rows
        eligible = sum(r["eligible"] for r in rows)
        summary.append({
            "method": name, "output_type": otype,
            "predicted_regions_per_image": n_pred if n_pred else round(
                float(np.mean([len(v) for v in fed.values()])), 2),
            "n_images": 253, "n_gt_regions": 506,
            "n_regions_with_eligible_prediction": eligible,
            "coverage_fraction": round(eligible / 506, 6),
            "miou": float(np.mean([r["miou"] for r in rows])),
            "ari": float(np.mean([r["ari"] for r in rows])),
            "prediction_artifact": str(folder.relative_to(ROOT)),
        })
        s = summary[-1]
        print(f"  {name:42s} [{otype:9s}] eligible {eligible:3d}/506  "
              f"mIoU {s['miou']:.6f}  ARI {s['ari']:.6f}")
        if otype == "partition" and not sampled:
            dump_samples(name, raw, fed, sorted(raw)[:3]); sampled = True

    with open(OUT / "rwtd_unified_complete_partitions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)

    names = list(per_method)
    with open(OUT / "rwtd_unified_complete_partitions_per_region.csv", "w", newline="") as f:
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
    with open(OUT / "rwtd_unified_complete_partitions_paired.json", "w") as f:
        json.dump(stats, f, indent=2)
    print()
    for k, v in stats["comparisons"].items():
        print(f"  {k:66s} d={v['mean_diff']:+.6f} CI[{v['ci_lo']:+.6f},{v['ci_hi']:+.6f}] "
              f"p={v['p_permutation']:.5f} W/T/L={v['wins']}/{v['ties']}/{v['losses']}")


if __name__ == "__main__":
    main()
