#!/usr/bin/env python3
"""Score the shared-generator control experiment with THE unified evaluator.

`score_method` is imported from scripts/eval_rwtd_unified.py -- the same function object
used for every official RWTD number. There is no second metric implementation here.

Populations (per the experiment spec):
  RWTD  -- the canonical 253-image / 506-region population the unified evaluator uses.
  STLD  -- the full canonical 200-image / 400-region population. No common-182.

Missing-output policy is the RWTD one for both datasets: a region with no eligible
prediction contributes 0 and stays in the denominator.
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

from eval_rwtd_unified import score_method, population_253, load_gt as load_rwtd_gt  # noqa: E402

WORK = Path("/home/nada/shared_gen_control")


def load_dataset(dataset: str):
    if dataset == "rwtd":
        keep = population_253()
        gt = load_rwtd_gt(keep)
        return keep, gt
    if dataset == "stld":
        from stld_adapter import load_gt as load_stld_gt, population_ids

        keep = {int(i) for i in population_ids()}
        return keep, load_stld_gt()
    raise SystemExit(f"unknown dataset {dataset}")


def registry(dataset: str) -> list[tuple[str, str, str, bool, Path]]:
    """(row, analysis, output_type, gt_used_to_build_prediction, folder)"""
    run = WORK / "runs" / dataset
    ora = WORK / "oracles" / dataset
    rd = WORK / "readout" / dataset
    return [
        ("Raw generator output (default merge)", "automatic", "partition", False,
         run / "official_masks"),
        ("Frozen readout: Stage-A core", "automatic", "partition", False,
         rd / "stagea/strict_ptd_learned/official_masks"),
        ("Frozen readout: Stage-A + safe repair", "automatic", "partition", False,
         rd / "acute/texturesam2_acute_learned_rescue/official_masks"),
        ("Best single proposal", "availability", "partition", True,
         ora / "single_proposal_oracle/official_export"),
        ("Best grouped candidate", "availability", "partition", True,
         ora / "compatible_component_oracle/official_export"),
        ("Best top-k union", "availability", "partition", True,
         ora / "topk_union_oracle/official_export"),
        ("Best repair candidate", "availability", "partition", True,
         ora / "rescue_candidate_oracle/official_export"),
        ("Best finite-family candidate", "availability", "partition", True,
         ora / "bank_upper_bound_oracle/official_export"),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["rwtd", "stld"])
    ap.add_argument("--output", type=Path,
                    default=ROOT / "artifact/results/shared_generator_rwtd_stld_control")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    keep, gt = load_dataset(args.dataset)
    n_regions = sum(len(v) for v in gt.values())
    print(f"[{args.dataset}] images={len(gt)}  regions={n_regions}\n")

    per, summary = {}, []
    for row, analysis, otype, gt_used, folder in registry(args.dataset):
        if not folder.exists():
            print(f"  MISSING   {row}  ({folder})")
            continue
        rows = score_method(folder, otype, gt, keep)
        per[row] = rows
        elig = sum(r["eligible"] for r in rows)
        summary.append({
            "dataset": args.dataset, "experiment": row, "analysis": analysis,
            "output_type": otype,
            "gt_used_to_build_prediction": "yes" if gt_used else "no",
            "n_images": len(gt), "n_gt_regions": n_regions,
            "n_regions_with_eligible_prediction": elig,
            "miou": float(np.mean([r["miou"] for r in rows])),
            "ari": float(np.mean([r["ari"] for r in rows])),
            "prediction_artifact": str(folder),
        })
        s = summary[-1]
        print(f"  [{analysis:12s}] {row:40s} {elig:4d}/{n_regions}  "
              f"mIoU {s['miou']:.6f}  ARI {s['ari']:.6f}")

    if not summary:
        print("no rows scored")
        return 1

    out_csv = args.output / f"{args.dataset}_shared_control_results.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    names = list(per)
    with open(args.output / f"{args.dataset}_shared_control_per_region.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "gt_label"]
                   + [f"{n}::{m}" for n in names for m in ("eligible", "miou", "ari")])
        for i in range(n_regions):
            base = per[names[0]][i]
            out = [base["image_id"], base["gt_label"]]
            for n in names:
                r = per[n][i]
                assert (r["image_id"], r["gt_label"]) == (base["image_id"], base["gt_label"])
                out += [r["eligible"], f"{r['miou']:.10f}", f"{r['ari']:.10f}"]
            w.writerow(out)

    (args.output / f"{args.dataset}_shared_control_results.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(f"\nwrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
