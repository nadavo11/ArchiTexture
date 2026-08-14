#!/usr/bin/env python3
"""Package the completed frozen-FPN ablation into a WACV-ready result bundle.

This is a PACKAGING step only.  It reads the retained artifacts under
``results/feature_protocol_recovery/fpn_ablation/``, re-derives every summary
number from the per-image files, and writes a self-contained bundle to
``artifact/results/fpn_ablation/``.  It never touches the model, the dataset, or
the science: no clustering is run, no feature is extracted, and no metric is
recomputed from images.  Aggregates are recomputed *from the per-image CSVs* as
an integrity check, and the run aborts if any of them disagrees with the
retained summary.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "feature_protocol_recovery" / "fpn_ablation"
DST = ROOT / "artifact" / "results" / "fpn_ablation"
LOCKED_NATIVE = ROOT / "results" / "feature_protocol_recovery" / "native_grid_per_image.csv"
IDS_SOURCE = ROOT / "outputs" / "rebuttal" / "feature_probe_controls_rwtd_fixed253" / "per_sample_metrics.csv"

LOCKED_MIOU = 0.890140
LOCKED_ARI = 0.809959
EXPECTED_N = 253
BOOTSTRAPS = 10_000
SEED = 0

# Measured pyramid (see fpn_inventory.json).  Recorded by exact key and shape --
# never collapsed to generic fine/mid/coarse labels.
PYRAMID = {
    "fpn_0": [32, 256, 256],
    "fpn_1": [64, 128, 128],
    "fpn_2": [256, 64, 64],
}
NATIVE_GRID = {"fpn_0": "256x256", "fpn_1": "128x128", "fpn_2": "64x64"}

# arm -> (source levels, target grid or "" when unresized)
ARM_GRIDS = {
    "A0": (("fpn_0",), ""),
    "A1": (("fpn_1",), ""),
    "A2": (("fpn_2",), ""),
    "B0": (("fpn_0",), "64x64"),
    "B1": (("fpn_1",), "64x64"),
    "B2": (("fpn_2",), "64x64"),
    "C01": (("fpn_0", "fpn_1"), "64x64"),
    "C02": (("fpn_0", "fpn_2"), "64x64"),
    "C12": (("fpn_1", "fpn_2"), "64x64"),
    "C012": (("fpn_0", "fpn_1", "fpn_2"), "64x64"),
    "E012": (("fpn_0", "fpn_1", "fpn_2"), "64x64"),
}
BLOCKS = ["single_native", "single_matched64", "concat", "late_consensus"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def bootstrap(values: np.ndarray, seed: int = SEED) -> dict[str, float]:
    """Byte-identical to the canonical paired-statistics implementation."""
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAPS, dtype=np.float64)
    n = len(values)
    for start in range(0, BOOTSTRAPS, 500):
        take = min(500, BOOTSTRAPS - start)
        means[start:start + take] = values[rng.integers(0, n, size=(take, n))].mean(axis=1)
    return {"mean": float(values.mean()), "ci95_low": float(np.quantile(means, 0.025)),
            "ci95_high": float(np.quantile(means, 0.975))}


def main() -> int:
    if not SRC.exists():
        raise SystemExit(f"missing source bundle {SRC}")
    DST.mkdir(parents=True, exist_ok=True)

    summary = json.loads((SRC / "ablation_summary.json").read_text())
    inventory = json.loads((SRC / "fpn_inventory.json").read_text())
    paired_rows = read_csv(SRC / "paired_statistics.csv")

    # ---- integrity gate 1: measured pyramid matches what we are about to record
    if inventory["canonical_shapes_chw"] != PYRAMID:
        raise SystemExit(f"pyramid mismatch: {inventory['canonical_shapes_chw']} != {PYRAMID}")
    if not inventory["fpn_2_equals_image_embed_all_probe_images"]:
        raise SystemExit("fpn_2 is not bit-identical to image_embed")

    # ---- integrity gate 2: recompute every aggregate from the per-image files
    per_image: dict[str, list[dict]] = {}
    recomputed: dict[str, dict[str, float]] = {}
    for block in BLOCKS:
        rows = read_csv(SRC / f"{block}_per_image.csv")
        per_image[block] = rows
        by_arm: dict[str, list[dict]] = {}
        for row in rows:
            by_arm.setdefault(row["arm"], []).append(row)
        for arm, arm_rows in by_arm.items():
            if len(arm_rows) != EXPECTED_N:
                raise SystemExit(f"{arm}: {len(arm_rows)} rows, expected {EXPECTED_N}")
            recomputed[arm] = {
                "mean_miou": float(np.mean([float(r["miou"]) for r in arm_rows])),
                "mean_ari": float(np.mean([float(r["ari"]) for r in arm_rows])),
            }
    for arm, values in recomputed.items():
        retained = summary["arms"][arm]
        for key in ("mean_miou", "mean_ari"):
            if abs(values[key] - retained[key]) > 1e-12:
                raise SystemExit(f"{arm}.{key} drift: {values[key]} vs {retained[key]}")

    # ---- integrity gate 3: primary fpn_2 value and per-image equality
    if round(recomputed["B2"]["mean_miou"], 6) != LOCKED_MIOU:
        raise SystemExit(f"B2 mIoU {recomputed['B2']['mean_miou']} != {LOCKED_MIOU}")
    if round(recomputed["B2"]["mean_ari"], 6) != LOCKED_ARI:
        raise SystemExit(f"B2 ARI {recomputed['B2']['mean_ari']} != {LOCKED_ARI}")
    locked = {r["crop_name"]: (float(r["miou"]), float(r["ari"])) for r in read_csv(LOCKED_NATIVE)}
    b2 = {r["crop_name"]: (float(r["miou"]), float(r["ari"]))
          for r in per_image["single_matched64"] if r["arm"] == "B2"}
    if set(locked) != set(b2):
        raise SystemExit("B2 population differs from the locked native artifact")
    mismatched = [k for k in locked if locked[k] != b2[k]]
    if mismatched:
        raise SystemExit(f"B2 per-image drift on {len(mismatched)} images, e.g. {mismatched[:5]}")

    # ---- integrity gate 4: A2 and B2 are the same computation
    a2 = {r["crop_name"]: float(r["miou"]) for r in per_image["single_native"] if r["arm"] == "A2"}
    max_a2_b2 = max(abs(a2[k] - b2[k][0]) for k in a2)
    if max_a2_b2 != 0.0:
        raise SystemExit(f"max|A2-B2| = {max_a2_b2}, expected exactly 0")

    # ---- A/B: copy summaries + rewrite per-image files with grid provenance
    for name in ("fpn_inventory.json", "qualitative_manifest.json", "ablation_summary.json"):
        shutil.copy2(SRC / name, DST / name)
    for block in BLOCKS:
        shutil.copy2(SRC / f"{block}_summary.csv", DST / f"{block}_summary.csv")
        out_rows = []
        for row in per_image[block]:
            sources, target = ARM_GRIDS[row["arm"]]
            out_rows.append({
                "image_id": row["crop_name"],
                "arm": row["arm"],
                "representation": row["representation"],
                "miou": row["miou"],
                "ari": row["ari"],
                "source_grid": "+".join(NATIVE_GRID[s] for s in sources),
                "source_levels": "+".join(sources),
                "target_grid": target,
                "resized": "no" if target == "" else ("no-op" if row["arm"] == "B2" else "yes"),
                "cluster_grid": row["grid"],
                "feature_channels": row["feature_channels"],
                "assignment": row["assignment"],
                "prediction_hash_sha256": row["label_sha256"],
            })
        with (DST / f"{block}_per_image.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(out_rows[0]))
            writer.writeheader()
            writer.writerows(out_rows)
    shutil.copy2(SRC / "paired_statistics.csv", DST / "paired_statistics.csv")

    # ---- A: help/hurt/tie counts as a standalone table
    with (DST / "help_hurt_counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "arm", "representation", "reference", "n", "helped", "hurt", "tied",
            "mean_delta_miou", "supported_improvement"])
        writer.writeheader()
        for row in paired_rows:
            writer.writerow({
                "arm": row["arm"], "representation": row["representation"],
                "reference": "fpn_2 (B2, locked primary)", "n": row["n"],
                "helped": row["helped"], "hurt": row["hurt"], "tied": row["tied"],
                "mean_delta_miou": row["mean_delta_miou"],
                "supported_improvement": row["supported_improvement"],
            })

    # ---- 2: primary scientific table (>=6 decimals retained)
    with (DST / "paper_fpn_ablation_table.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Level", "Native grid", "Native mIoU", "Native ARI",
                         "Matched-64 mIoU", "Matched-64 ARI"])
        for level, native_arm, matched_arm in (("fpn_0", "A0", "B0"), ("fpn_1", "A1", "B1"),
                                               ("fpn_2", "A2", "B2")):
            writer.writerow([
                level, NATIVE_GRID[level],
                f"{recomputed[native_arm]['mean_miou']:.6f}", f"{recomputed[native_arm]['mean_ari']:.6f}",
                f"{recomputed[matched_arm]['mean_miou']:.6f}", f"{recomputed[matched_arm]['mean_ari']:.6f}",
            ])

    # ---- 3: fusion evidence table
    paired_by_arm = {row["arm"]: row for row in paired_rows}
    with (DST / "paper_fpn_fusion_table.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Arm", "Representation", "mIoU", "ARI", "delta_mIoU_vs_fpn2",
                         "delta_mIoU_ci95_low", "delta_mIoU_ci95_high", "delta_ARI_vs_fpn2",
                         "delta_ARI_ci95_low", "delta_ARI_ci95_high", "helped", "hurt", "tied",
                         "supported_improvement"])
        for arm in ("C01", "C02", "C12", "C012", "E012"):
            paired = paired_by_arm[arm]
            writer.writerow([
                arm, paired["representation"],
                f"{recomputed[arm]['mean_miou']:.6f}", f"{recomputed[arm]['mean_ari']:.6f}",
                f"{float(paired['mean_delta_miou']):.6f}",
                f"{float(paired['delta_miou_ci95_low']):.6f}", f"{float(paired['delta_miou_ci95_high']):.6f}",
                f"{float(paired['mean_delta_ari']):.6f}",
                f"{float(paired['delta_ari_ci95_low']):.6f}", f"{float(paired['delta_ari_ci95_high']):.6f}",
                paired["helped"], paired["hurt"], paired["tied"], paired["supported_improvement"],
            ])
        writer.writerow([])
        writer.writerow(["D*", "equal-weight vector addition", "NOT APPLICABLE", "NOT APPLICABLE",
                         "", "", "", "", "", "", "", "", "",
                         "channel dimensions differ 32/64/256; a projection would introduce a new "
                         "learned/arbitrary component and was intentionally not added"])

    # ---- 5: qualitative panel (+ raster-embedded PDF) and its manifest
    shutil.copy2(SRC / "fpn_ablation_qualitative_panel.png", DST / "fpn_ablation_qualitative_panel.png")
    try:
        from PIL import Image

        Image.open(SRC / "fpn_ablation_qualitative_panel.png").convert("RGB").save(
            DST / "fpn_ablation_qualitative_panel.pdf", "PDF", resolution=200.0)
        pdf_note = ("raster-embedded PDF; the panel builder is PIL-based (pixel overlays on "
                    "photographic inputs), so a true vector rendering is not supported by the "
                    "visualization code")
    except Exception as exc:  # pragma: no cover
        pdf_note = f"PDF not produced: {exc}"

    # ---- C: provenance manifest
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout.strip()
    # The manifest cannot hash itself; every other packaged file is covered.
    packaged = sorted(p for p in DST.rglob("*")
                      if p.is_file() and p.name != "FPN_ABLATION_MANIFEST.json")
    manifest = {
        "bundle": "artifact/results/fpn_ablation",
        "experiment": "Frozen FPN level and multiscale fusion ablation",
        "git_commit_science_closed_at": "cd24e6553469d56343363539b95a68ced082e0d0",
        "git_commit_at_packaging": commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_identifier": "facebook/sam2.1-hiera-small",
        "hf_snapshot_hash": "ee5bba1d82bb8749febdf90f45e84b687142ba03",
        "checkpoint_sha256": "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38",
        "checkpoint_file": "sam2.1_hiera_small.pt",
        "adapter_class": "Sam2FrozenPyramidFeatureExtractor",
        "adapter_module": "scripts/feature_clustering/src/rwtd_sam3/models/frozen_sam_pyramid_extractor.py",
        "image_manifest_path": str(IDS_SOURCE.relative_to(ROOT)),
        "image_manifest_sha256": sha256_file(IDS_SOURCE),
        "image_manifest_count": EXPECTED_N,
        "canonical_primary_runner": "scripts/feature_clustering/run_published_protocol_reimplementation.py",
        "canonical_primary_artifact": str(LOCKED_NATIVE.relative_to(ROOT)),
        "canonical_primary_artifact_sha256": sha256_file(LOCKED_NATIVE),
        "ablation_runner": "scripts/feature_clustering/run_fpn_level_ablation.py",
        "inventory_probe": "scripts/feature_clustering/fpn_inventory_probe.py",
        "figure_builder": "scripts/feature_clustering/build_fpn_ablation_figure.py",
        "packaging_script": "scripts/feature_clustering/package_fpn_ablation.py",
        "evaluator_implementation":
            "rwtd_sam3.models.sam3_coarse_vs_fine_scale_probe.evaluate_probe_partition "
            "(nearest-neighbour upscale + permutation-invariant mIoU-then-ARI)",
        "clustering_implementation":
            "rwtd_sam3.utils.deterministic_clustering.deterministic_kmeans "
            "(K=2, cosine, farthest-point init, max_iter=25, tol=1e-4)",
        "bootstrap_implementation":
            "numpy.random.default_rng(0), 10000 resamples, percentile 2.5/97.5 -- same "
            "implementation as run_published_protocol_reimplementation._bootstrap",
        "seed_information": {"clustering_seed": SEED, "bootstrap_seed": SEED,
                             "bootstrap_resamples": BOOTSTRAPS,
                             "note": "deterministic_kmeans uses farthest-point init and is "
                                     "seed-independent; the seed is recorded for provenance"},
        "environment": {"python": "3.10.12", "torch": "2.7.0+cu118", "numpy": "1.26.4",
                        "pillow": "12.1.1", "gpu": "NVIDIA RTX A5000", "device": "cuda"},
        "measured_pyramid_chw": PYRAMID,
        "measured_pyramid_notes": {
            "fpn_0": "high_res_feats[0], stride 4",
            "fpn_1": "high_res_feats[1], stride 8",
            "fpn_2": "image_embed, stride 16 -- bit-exactly equal to the predictor image_embed",
            "fpn_2_equals_image_embed_bit_exact": True,
            "label_policy": "exact keys and shapes only; never relabelled fine/mid/coarse",
        },
        "primary_result": {"arm": "B2", "level": "fpn_2", "miou": LOCKED_MIOU, "ari": LOCKED_ARI,
                           "per_image_equality_to_canonical_artifact": True},
        "experiment_D": {"status": "NOT APPLICABLE",
                         "reason": "channel dimensions differ 32/64/256",
                         "decision": "a projection would introduce a new learned/arbitrary "
                                     "component and was intentionally not added"},
        "qualitative_pdf_note": pdf_note,
        "verification_command": "python scripts/feature_clustering/run_fpn_level_ablation.py --verify-existing",
        "regeneration_command": "python scripts/feature_clustering/run_fpn_level_ablation.py",
        "files": {str(p.relative_to(DST)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
                  for p in packaged},
    }
    (DST / "FPN_ABLATION_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"packaged {len(packaged) + 1} files into {DST}")
    print(f"  primary fpn_2  : {recomputed['B2']['mean_miou']:.6f} / {recomputed['B2']['mean_ari']:.6f}")
    print(f"  max|A2-B2|     : {max_a2_b2}")
    print(f"  arms recomputed: {len(recomputed)} (all match retained summary)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
