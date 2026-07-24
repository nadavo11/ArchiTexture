#!/usr/bin/env python3
"""Reconstruct the canonical ArchiTexture learned bundles (v3->v4/v6/v8) from PTD.

PTD-only, seed 1337, defaults from each *TrainConfig. Uses the already-present
ConvNeXt-tiny encoder (the checkpoint the canonical final method loads). Does NOT
touch any eval-dataset labels and does NOT require the proposal bank.

Usage:
    python retrain_bundles.py --smoke      # tiny sample counts, validate chain
    python retrain_bundles.py              # full canonical defaults
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/home/nada/PycharmProjects/ArchiTexture")
ROUTE = REPO / "ArchiTexture_NeurIPS_ED_submission_20260502" / "proposal-space-route"
sys.path.insert(0, str(ROUTE))

PTD_ROOT = REPO / "datasets/ptd/extracted"  # loader resolves <root>/ptd/images
ENCODER = ROUTE / "artifacts/ptd_convnext_tiny.pt"  # default; override with --encoder
OUT = REPO / "results/canonical_method_rerun_2026_07_24/artifacts"
LOGS = REPO / "results/canonical_method_rerun_2026_07_24/logs"

from proposal_space_route.ptd_v3 import PTDV3TrainConfig, train_ptd_v3_models  # noqa: E402
from proposal_space_route.ptd_v4_set import PTDV4SetTrainConfig, train_ptd_v4_set_models  # noqa: E402
from proposal_space_route.ptd_v6_coverage import PTDV6CoverageTrainConfig, train_ptd_v6_coverage_models  # noqa: E402
from proposal_space_route.ptd_v8_partition import PTDV8PartitionTrainConfig, train_ptd_v8_partition_models  # noqa: E402


def _env(encoder: Path) -> dict:
    import torch
    try:
        import timm; timm_ver = timm.__version__; timm_path = timm.__file__
    except Exception:
        timm_ver = timm_path = None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm_ver,
        "timm_path": timm_path,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "ptd_root": str(PTD_ROOT),
        "encoder": str(encoder),
        "encoder_present": encoder.exists(),
        "git_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--match-original", action="store_true",
                    help="Use the per-step sample counts recovered from the original "
                         "surviving metrics JSONs (v3=900,v4=270,v6=1800,v8=160).")
    ap.add_argument("--encoder", type=Path, default=ENCODER,
                    help="Encoder checkpoint (default: ConvNeXt-tiny).")
    ap.add_argument("--tag", type=str, default=None, help="Override output tag.")
    args = ap.parse_args()
    encoder = args.encoder
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    assert PTD_ROOT.exists(), f"PTD data missing: {PTD_ROOT}"
    assert encoder.exists(), f"Encoder missing: {encoder}"

    tag = args.tag or ("smoke" if args.smoke else ("matched" if args.match_original else "full"))
    # canonical default sample counts; smoke shrinks them to validate the chain
    n = {"v3": 2000, "v4": 1400, "v6": 1800, "v8": 2400}
    if args.smoke:
        n = {"v3": 24, "v4": 20, "v6": 20, "v8": 24}
    elif args.match_original:
        # counts recovered from original surviving metrics JSONs (num_samples_generated)
        n = {"v3": 900, "v4": 270, "v6": 1800, "v8": 160}

    v3_bundle = OUT / f"ptd_v3_graph_bundle_{tag}.pkl"
    v3_metrics = OUT / f"ptd_v3_graph_metrics_{tag}.json"
    v4_bundle = OUT / f"ptd_v4_set_bundle_{tag}.pkl"
    v4_metrics = OUT / f"ptd_v4_set_metrics_{tag}.json"
    v6_bundle = OUT / f"ptd_v6_coverage_bundle_{tag}.pkl"
    v6_metrics = OUT / f"ptd_v6_coverage_metrics_{tag}.json"
    v8_bundle = OUT / f"ptd_v8_partition_bundle_{tag}.pkl"
    v8_metrics = OUT / f"ptd_v8_partition_metrics_{tag}.json"

    run = {"tag": tag, "env": _env(encoder), "sample_counts": n, "steps": {}}
    (OUT / f"environment_{tag}.json").write_text(json.dumps(run["env"], indent=2) + "\n")

    def step(name, fn):
        t0 = time.time()
        print(f"[{tag}] === training {name} ===", flush=True)
        m = fn()
        dt = round(time.time() - t0, 1)
        run["steps"][name] = {"seconds": dt, "metrics": m}
        print(f"[{tag}] {name} done in {dt}s: {json.dumps(m, sort_keys=True)}", flush=True)

    step("v3", lambda: train_ptd_v3_models(PTDV3TrainConfig(
        ptd_root=PTD_ROOT, ptd_encoder_ckpt=encoder, out_bundle=v3_bundle,
        out_metrics_json=v3_metrics, num_samples=n["v3"], random_seed=1337)))
    step("v4", lambda: train_ptd_v4_set_models(PTDV4SetTrainConfig(
        ptd_root=PTD_ROOT, ptd_encoder_ckpt=encoder, ptd_v3_bundle=v3_bundle,
        out_bundle=v4_bundle, out_metrics_json=v4_metrics, num_samples=n["v4"], random_seed=1337)))
    step("v6", lambda: train_ptd_v6_coverage_models(PTDV6CoverageTrainConfig(
        ptd_root=PTD_ROOT, ptd_encoder_ckpt=encoder, ptd_v3_bundle=v3_bundle,
        out_bundle=v6_bundle, out_metrics_json=v6_metrics, num_samples=n["v6"], random_seed=1337)))
    step("v8", lambda: train_ptd_v8_partition_models(PTDV8PartitionTrainConfig(
        ptd_root=PTD_ROOT, ptd_encoder_ckpt=encoder, ptd_v3_bundle=v3_bundle,
        out_bundle=v8_bundle, out_metrics_json=v8_metrics, num_samples=n["v8"], random_seed=1337)))

    (OUT / f"runtime_{tag}.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"[{tag}] ALL BUNDLES WRITTEN under {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
