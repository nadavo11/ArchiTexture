#!/usr/bin/env python3
"""Unified paired comparisons: SAM2.1-small against every frozen-feature control.

Reads the official per-region scores and runs paired statistics over the 506 annotated
regions. No rescoring: the values come straight from the official package.

Usage:  python scripts/eval_feature_control_paired.py
"""
from __future__ import annotations
import csv, json, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from eval_rwtd_unified import paired, SEED, DRAWS  # noqa: E402

PKG = ROOT/"artifact/results/official_rwtd_unified"
REF = "SAM2.1-small"
CONTROLS = ["DINOv3-ViT-S/16", "SAM2.1-large", "Mask2Former-Swin-S", "DINOv2-small",
            "CLIP ViT-B/32", "RGB/Lab/Gabor", "Random features"]

def main():
    commit = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    per = list(csv.DictReader(open(PKG/"rwtd_all_experiments_unified_per_region.csv")))
    assert len(per) == 506
    def vec(name, metric): return np.array([float(r[f"{name}::{metric}"]) for r in per])

    stats = {"seed": SEED, "draws": DRAWS, "n_regions": 506,
             "unit": "annotated ground-truth region",
             "test": "paired bootstrap percentile CI + paired sign-flip permutation",
             "reference": REF, "commit": commit,
             "source": "artifact/results/official_rwtd_unified/rwtd_all_experiments_unified_per_region.csv",
             "comparisons": {}}
    rows = []
    for c in CONTROLS:
        for metric in ("ari", "miou"):
            v = paired(vec(REF, metric), vec(c, metric))
            stats["comparisons"][f"{REF} minus {c} [{metric}]"] = v
            rows.append({"reference": REF, "control": c, "metric": metric,
                         "n_regions": v["n"], "mean_diff": v["mean_diff"],
                         "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"],
                         "p_permutation": v["p_permutation"],
                         "wins": v["wins"], "ties": v["ties"], "losses": v["losses"],
                         "excludes_zero": "yes" if (v["ci_lo"] > 0) or (v["ci_hi"] < 0) else "no",
                         "seed": SEED, "draws": DRAWS, "commit": commit})
    (PKG/"feature_control_paired_statistics.json").write_text(json.dumps(stats, indent=2)+"\n")
    with open(PKG/"feature_control_paired_statistics.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"  {r['control']:20s} [{r['metric']:4s}] d={r['mean_diff']:+.6f} "
              f"CI[{r['ci_lo']:+.6f},{r['ci_hi']:+.6f}] p={r['p_permutation']:.5f} "
              f"W/T/L={r['wins']}/{r['ties']}/{r['losses']}  excl0={r['excludes_zero']}")

if __name__ == "__main__":
    main()
