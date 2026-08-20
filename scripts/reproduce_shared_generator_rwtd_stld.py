#!/usr/bin/env python3
"""ONE entry point for the shared-generator RWTD/STLD control experiment.

    python scripts/reproduce_shared_generator_rwtd_stld.py --validate       # checks only
    python scripts/reproduce_shared_generator_rwtd_stld.py --evaluate-only  # score + tables
    python scripts/reproduce_shared_generator_rwtd_stld.py --generate       # full rerun (GPU)

The experiment: ONE frozen deterministic proposal-generation configuration is run from
scratch on BOTH RWTD and STLD; both banks are built with the same tool and the same
arguments; the same frozen RWTD-trained readout is applied to both; the same five
availability ceilings are computed for both; and everything is scored by the one unified
binary-partition evaluator. Only the input dataset changes.

Full regeneration needs a GPU and roughly an hour; --evaluate-only reuses the retained
banks and predictions.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "artifact/results/shared_generator_rwtd_stld_control"
WORK = Path("/home/nada/shared_gen_control")
S = ROOT / "scripts/shared_generator_control"
PY = "/home/nada/PycharmProjects/ArchiTexture/external/gal_env/openworldsam_reproducer/bin/python"

DATASETS = ("rwtd", "stld")


def banner(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> int:
    import os

    e = dict(os.environ)
    e.setdefault("PYTHONNOUSERSITE", "1")
    if env:
        e.update(env)
    return subprocess.run(cmd, cwd=str(cwd or ROOT), env=e).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--generate", action="store_true",
                   help="regenerate both proposal banks from scratch on GPU, then evaluate")
    g.add_argument("--evaluate-only", action="store_true",
                   help="score the retained banks/predictions and emit tables (default)")
    g.add_argument("--validate", action="store_true", help="run validation checks only")
    args = ap.parse_args()

    banner("STEP 1  Frozen generator configuration (written before any result was seen)")
    run([PY, str(S / "write_frozen_generator_config.py")])

    if args.generate:
        banner("STEP 2  Generate both proposal banks from scratch (GPU, ~1h)")
        run(["bash", str(WORK / "stage_images.sh")])
        run(["bash", str(WORK / "stage_dataset_roots.sh")])
        run(["bash", str(WORK / "stage_baseline_ids.sh")])
        run(["bash", str(WORK / "run_generation.sh")])
        banner("STEP 3  Bank build + frozen readout + shared oracle analysis, both datasets")
        for ds in DATASETS:
            run(["bash", str(WORK / "run_downstream.sh"), ds])
    else:
        banner("STEP 2-3  Using retained banks and predictions (pass --generate to rerun)")

    if not args.validate:
        banner("STEP 4  Score both datasets with THE unified binary-partition evaluator")
        for ds in DATASETS:
            run([PY, str(S / "eval_shared_control.py"), "--dataset", ds])

        banner("STEP 5  Combined result table")
        rows = []
        for ds in DATASETS:
            p = PKG / f"{ds}_shared_control_results.csv"
            if p.exists():
                rows += list(csv.DictReader(open(p)))
        if rows:
            print(f"{'Dataset':7s} {'Method / readout':40s} {'GT-aided':9s} "
                  f"{'N':>9s} {'mIoU':>8s} {'ARI':>8s}")
            for r in rows:
                n = f"{r['n_regions_with_eligible_prediction']}/{r['n_gt_regions']}"
                print(f"{r['dataset']:7s} {r['experiment']:40s} "
                      f"{r['gt_used_to_build_prediction']:9s} {n:>9s} "
                      f"{float(r['miou']):8.4f} {float(r['ari']):8.4f}")

        banner("STEP 6  Bank statistics")
        for ds in DATASETS:
            p = WORK / f"banks/{ds}_build_result.json"
            if p.exists():
                print(f"  {ds}: {p.read_text().strip()[:400]}")

    banner("STEP 7  Validation")
    rc = run([PY, str(S / "validate_shared_control.py")])

    banner("NOTE ON ORACLE ROWS")
    print("  The official unified RWTD analysis does not define separate top-1/3/5/10")
    print("  union-oracle rows; it defines a single best top-k union over k<=6. To preserve")
    print("  exact methodological identity, no new per-k rows were introduced.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
