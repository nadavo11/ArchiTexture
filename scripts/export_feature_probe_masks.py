#!/usr/bin/env python3
"""Regenerate and export the frozen-feature clustering predictions as binary masks.

The Table-1 feature probe saved only per-image metrics, never its predicted partitions,
so its numbers could not be re-scored under the unified RWTD evaluator. This script
re-runs the *same deterministic probe* (cosine k=2, farthest-point init, 25 iterations,
tol 1e-4, no restarts) and writes each prediction as `mask_0_<id>.png`, i.e. cluster 0;
cluster 1 is its exact complement and is reconstructed by the unified evaluator.

This is a regeneration of existing results, not a new experiment: no retraining, no
tuning, no protocol change. Every regenerated prediction is validated by recomputing the
probe's original metric from it and requiring an exact match against the retained
per-image CSV.

Usage:  python scripts/export_feature_probe_masks.py
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np, cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/feature_clustering/src"))
sys.path.insert(0, str(ROOT / "scripts/feature_clustering"))

from rwtd_sam3.data.rwtd import iter_rwtd_samples
from rwtd_sam3.models.sam3_coarse_vs_fine_scale_probe import (
    cluster_embedding_map_kmeans,
    evaluate_probe_partition,
)
from run_fixed253_feature_controls import ExtendedSource, ALL_MODEL_IDS, GRID, SEED, METRIC

OUT = ROOT / "artifact/results/feature_probe_masks"
RETAINED = {
    "sam2.1-small":  ROOT/"outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
    "dinov2":        ROOT/"outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
    "clip":          ROOT/"outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
    "rgb-lab-gabor": ROOT/"outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
    "random":        ROOT/"outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
    "sam2.1-large":  ROOT/"outputs/rebuttal/feature_probe_controls_rwtd_fixed253_addamodel/per_sample_metrics.csv",
    "dinov3":        ROOT/"outputs/rebuttal/feature_probe_controls_rwtd_fixed253_dinov3/per_sample_metrics.csv",
    "mask2former":   ROOT/"outputs/rebuttal/feature_probe_controls_rwtd_fixed253_mask2former/per_sample_metrics.csv",
}

def population_253() -> set[str]:
    import re
    d = ROOT/"ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/reports/repro_upstream_eval/official_0p3_masks"
    return {m.group(2) for f in d.iterdir() if (m := re.match(r"mask_(\d+)_(\d+)\.png", f.name))}

def retained_rows(source):
    out = {}
    for r in csv.DictReader(open(RETAINED[source])):
        if r["source"] == source:
            out[r["crop_name"]] = (float(r["miou"]), float(r["ari"]))
    return out

def main():
    keep = population_253()
    samples = [s for s in iter_rwtd_samples(split="all", dataset_id=str(ROOT/"datasets/RWTD"))
               if s.crop_name in keep]
    assert len(samples) == 253, f"expected 253, got {len(samples)}"
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for source in RETAINED:
        ref = retained_rows(source)
        assert len(ref) == 253, f"{source}: retained rows {len(ref)}"
        d = OUT / source.replace(".", "_"); d.mkdir(parents=True, exist_ok=True)
        src = ExtendedSource(source, ALL_MODEL_IDS.get(source, source), "cuda", SEED, GRID)
        n_exact = 0; worst = 0.0
        for s in samples:
            feat = src.extract(s.image)
            lab = cluster_embedding_map_kmeans(feat, num_clusters=2, metric=METRIC,
                                               max_iterations=25, tolerance=1e-4)
            r = evaluate_probe_partition(sample=s, coarsest_grid_label_map=lab)
            rm, ra = ref[s.crop_name]
            worst = max(worst, abs(r.eval_miou - rm), abs(r.eval_ari - ra))
            n_exact += int(abs(r.eval_miou - rm) < 1e-9 and abs(r.eval_ari - ra) < 1e-9)
            mask = (np.asarray(r.image_space_label_map) == 0).astype(np.uint8) * 255
            cv2.imwrite(str(d / f"mask_0_{s.crop_name}.png"), mask)
        report[source] = {"n": len(samples), "n_exact_match": n_exact, "max_abs_delta": worst,
                          "export_dir": str(d.relative_to(ROOT))}
        print(f"{source:16s} exported 253  exact-match {n_exact}/253  max|delta|={worst:.2e}", flush=True)
        del src
    (OUT/"regeneration_validation.json").write_text(json.dumps(report, indent=2)+"\n")
    allok = all(v["n_exact_match"] == 253 for v in report.values())
    print("\nVALIDATION:", "ALL 8 SOURCES REPRODUCE RETAINED METRICS EXACTLY" if allok else "MISMATCH - DO NOT USE")

if __name__ == "__main__":
    main()
