#!/usr/bin/env python3
"""Run the frozen RWTD feature-clustering diagnostic on STLD, unchanged.

This is a byte-for-byte port of `scripts/export_feature_probe_masks.py` with exactly one
difference: the samples come from the STLD adapter instead of `iter_rwtd_samples`. Every
element of the method is imported from the same modules the RWTD run uses:

    ExtendedSource / ALL_MODEL_IDS / GRID / SEED / METRIC   <- run_fixed253_feature_controls
    cluster_embedding_map_kmeans                            <- sam3_coarse_vs_fine_scale_probe
    evaluate_probe_partition (upsampling to image space)    <- sam3_coarse_vs_fine_scale_probe

Nothing is trained, tuned, thresholded, or selected on STLD. The clustering is the same
deterministic cosine k=2 with farthest-point init, 25 iterations, tol 1e-4, no restarts,
on the same (64, 64) grid with the same seed.

Predictions are written as `mask_0_<id>.png`, i.e. cluster 0; cluster 1 is its exact
complement and is reconstructed by the unified evaluator's partition serialization.

Usage:  python scripts/stld_zero_adaptation/export_stld_feature_probe_masks.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/feature_clustering/src"))
sys.path.insert(0, str(ROOT / "scripts/feature_clustering"))
sys.path.insert(0, str(ROOT / "scripts/stld_zero_adaptation"))

from rwtd_sam3.models.sam3_coarse_vs_fine_scale_probe import (  # noqa: E402
    cluster_embedding_map_kmeans,
    evaluate_probe_partition,
)
from run_fixed253_feature_controls import (  # noqa: E402
    ExtendedSource,
    ALL_MODEL_IDS,
    GRID,
    SEED,
    METRIC,
)
from stld_adapter import iter_stld_samples, EXPECTED_N_IMAGES  # noqa: E402

# Exactly the eight representations of the official RWTD frozen-feature diagnostic.
SOURCES = [
    "sam2.1-small",
    "dinov3",
    "sam2.1-large",
    "mask2former",
    "dinov2",
    "clip",
    "rgb-lab-gabor",
    "random",
]

DEFAULT_OUT = ROOT / "artifact/results/stld_zero_adaptation_audit/stld_feature_probe_masks"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", nargs="+", default=SOURCES)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    samples = list(iter_stld_samples())
    assert len(samples) == EXPECTED_N_IMAGES, f"expected {EXPECTED_N_IMAGES}, got {len(samples)}"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report = {}
    for source in args.sources:
        d = args.output_dir / source.replace(".", "_")
        d.mkdir(parents=True, exist_ok=True)
        src = ExtendedSource(source, ALL_MODEL_IDS.get(source, source), "cuda", SEED, GRID)
        hashes = {}
        for s in samples:
            feat = src.extract(s.image)
            lab = cluster_embedding_map_kmeans(
                feat, num_clusters=2, metric=METRIC, max_iterations=25, tolerance=1e-4
            )
            r = evaluate_probe_partition(sample=s, coarsest_grid_label_map=lab)
            mask = (np.asarray(r.image_space_label_map) == 0).astype(np.uint8) * 255
            out_path = d / f"mask_0_{s.crop_name}.png"
            cv2.imwrite(str(out_path), mask)
            hashes[s.crop_name] = hashlib.sha256(out_path.read_bytes()).hexdigest()
        report[source] = {
            "n": len(samples),
            "export_dir": str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d),
            "prediction_sha256": hashes,
        }
        print(f"{source:16s} exported {len(samples)} STLD masks", flush=True)
        del src

    (args.output_dir / "stld_feature_mask_checksums.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print("\nDone. Nothing was trained, tuned, or selected on STLD.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
