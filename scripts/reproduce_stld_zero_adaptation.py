#!/usr/bin/env python3
"""ONE command for the whole STLD zero-adaptation audit.

    python scripts/reproduce_stld_zero_adaptation.py             # validate + report
    python scripts/reproduce_stld_zero_adaptation.py --rerun     # also regenerate masks (GPU)

A reviewer should not need to find five scripts. This emits, in order:

  * the frozen RWTD config and checkpoint hash verification
  * the canonical full STLD population and its digest
  * the frozen-feature diagnostic result on STLD
  * the raw SAM proposal baseline on STLD
  * the rows that CANNOT be produced, and why
  * the evaluator hash
  * the PASS/FAIL validation summary and the admission verdict

The admission verdict is FAIL -- PURGE STLD. Nothing in this script hides that: the
rows it does report are a partial audit, not an admissible experiment.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "artifact/results/stld_zero_adaptation_audit"
S = ROOT / "scripts/stld_zero_adaptation"

NOT_REPRODUCIBLE = [
    ("Learned grouping with safe repair", "automatic",
     "needs an STLD proposal bank; RWTD's bank generator is unrecoverable"),
    ("Learned grouping, no repair", "automatic", "same"),
    ("Learned one-proposal selector", "automatic", "same"),
    ("Best single proposal", "availability", "same"),
    ("Best top-k union", "availability", "same"),
    ("Best finite-family candidate", "availability", "same"),
    ("Best repair candidate", "availability", "same"),
    ("Best grouped candidate", "availability", "same"),
    ("TextureSAM public checkpoint", "comparator",
     "no retained STLD prediction bank; inference pipeline not present"),
]


def run(cmd: list[str], title: str) -> int:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rerun", action="store_true",
                    help="regenerate the frozen-feature masks on GPU before scoring")
    args = ap.parse_args()
    py = sys.executable

    run([py, str(S / "write_rwtd_frozen_config.py")],
        "STEP 1  Freeze the RWTD source of truth (paths, hashes, checkpoints)")

    run([py, str(S / "stld_adapter.py")],
        "STEP 2  Canonical full-STLD population manifest (200 images / 400 regions)")

    if args.rerun:
        run([py, str(S / "export_stld_feature_probe_masks.py")],
            "STEP 3  Re-run the frozen feature diagnostic on STLD (unchanged, GPU)")
    else:
        print(f"\n{'=' * 78}\nSTEP 3  Frozen feature masks: using retained export "
              f"(pass --rerun to regenerate)\n{'=' * 78}")

    run([py, str(S / "eval_stld_zero_adaptation.py")],
        "STEP 4  Score STLD with THE unified evaluator (imported score_method)")

    print(f"\n{'=' * 78}\nSTEP 5  Result table\n{'=' * 78}")
    csv_path = PKG / "stld_all_experiments_unified.csv"
    if csv_path.exists():
        print(f"{'row':24s} {'analysis':12s} {'GT-aided':9s} {'N':>7s} {'mIoU':>9s} {'ARI':>9s}")
        for r in csv.DictReader(open(csv_path)):
            n = f"{r['n_regions_with_eligible_prediction']}/{r['n_gt_regions']}"
            print(f"{r['experiment']:24s} {r['analysis']:12s} "
                  f"{r['gt_used_to_build_prediction']:9s} {n:>7s} "
                  f"{float(r['miou']):9.4f} {float(r['ari']):9.4f}")

    print(f"\n{'=' * 78}\nSTEP 6  Rows that CANNOT be produced under the admission rule\n{'=' * 78}")
    for row, analysis, why in NOT_REPRODUCIBLE:
        print(f"  {row:36s} [{analysis:12s}] {why}")

    rc = run([py, str(S / "validate_stld_package.py")],
             "STEP 7  Validation")

    print(f"\n{'=' * 78}\nADMISSION VERDICT\n{'=' * 78}")
    print("  FAIL -- PURGE STLD")
    print("  The frozen proposal-generation method cannot be applied to STLD: the RWTD")
    print("  proposal bank was built by a VLM/OpenWorldSAM referring-segmentation chain")
    print("  whose code was never captured and whose source repo has no git provenance.")
    print("  Requirement 5 (same frozen proposal generation) is therefore unsatisfiable.")
    print("  See artifact/results/stld_zero_adaptation_audit/STLD_PURGE_REPORT.md")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
