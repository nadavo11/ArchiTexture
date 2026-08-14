#!/usr/bin/env python3
"""Frozen SAM2.1-small FPN level + multiscale-fusion ablation on RWTD-253.

Answers one predeclared question: why is ``fpn_2`` the primary frozen-feature
level?  Every arm reuses the locked native protocol end to end --- the same
forward pass, the same per-location channel L2 normalization, the same
deterministic cosine K=2 Lloyd clustering, the same nearest-neighbour label
upscale, and the same permutation-invariant mIoU-then-ARI evaluator.  The only
thing that varies is which frozen tensor(s) feed the readout.

Arms (all predeclared before any result was inspected):
  A0/A1/A2  single level on its own native grid (no spatial resize)
  B0/B1/B2  single level bilinearly aligned to 64x64 (B2 is a no-op)
  C01/C02/C12/C012  per-level-normalized channel concatenation at 64x64
  D*        equal-weight vector averaging --- SKIPPED, channel dims differ
  E012      deterministic three-level late consensus, anchored on fpn_2

No median filtering, no average pooling, no flip averaging, no PCA, no learned
projection, no weight sweep, no mask post-processing.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FC = ROOT / "scripts" / "feature_clustering"
for path in (str(ROOT), str(FC), str(FC / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from control_feature_probe import SOURCES  # noqa: E402
from rwtd_sam3.data.rwtd import iter_rwtd_samples  # noqa: E402
from rwtd_sam3.models.frozen_sam_pyramid_extractor import (  # noqa: E402
    build_frozen_sam_pyramid_extractor,
)
from rwtd_sam3.models.sam3_coarse_vs_fine_scale_probe import (  # noqa: E402
    cluster_embedding_map_kmeans,
    evaluate_probe_partition,
)

MODEL_ID = SOURCES["sam2.1-small"]
GRID = (64, 64)
K = 2
METRIC = "cosine"
MAX_ITER = 25
TOL = 1e-4
SEED = 0
BOOTSTRAPS = 10_000
LEVELS = ("fpn_0", "fpn_1", "fpn_2")

OUT = ROOT / "results" / "feature_protocol_recovery" / "fpn_ablation"
IDS_SOURCE = ROOT / "outputs" / "rebuttal" / "feature_probe_controls_rwtd_fixed253" / "per_sample_metrics.csv"
LOCKED_NATIVE = ROOT / "results" / "feature_protocol_recovery" / "native_grid_per_image.csv"
LOCKED_MIOU = 0.890140
LOCKED_ARI = 0.809959

# Predeclared arm registry: name -> (kind, levels, grid label)
NATIVE_ARMS = {"A0": "fpn_0", "A1": "fpn_1", "A2": "fpn_2"}
MATCHED_ARMS = {"B0": "fpn_0", "B1": "fpn_1", "B2": "fpn_2"}
CONCAT_ARMS = {
    "C01": ("fpn_0", "fpn_1"),
    "C02": ("fpn_0", "fpn_2"),
    "C12": ("fpn_1", "fpn_2"),
    "C012": ("fpn_0", "fpn_1", "fpn_2"),
}
REFERENCE_ARM = "B2"  # identical to the locked primary fpn_2 result


def _ids() -> list[str]:
    with IDS_SOURCE.open(newline="") as handle:
        ids = [row["crop_name"] for row in csv.DictReader(handle) if row["source"] == "sam2.1-small"]
    if len(ids) != 253 or len(set(ids)) != 253:
        raise RuntimeError(f"Expected 253 unique current IDs, got {len(ids)} / {len(set(ids))}.")
    return ids


def _locked_native() -> dict[str, tuple[float, float]]:
    with LOCKED_NATIVE.open(newline="") as handle:
        return {r["crop_name"]: (float(r["miou"]), float(r["ari"])) for r in csv.DictReader(handle)}


def _align(feature: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Canonical matched-control spatial convention: bilinear, align_corners=False."""
    tensor = torch.from_numpy(feature)[None]
    return F.interpolate(tensor.float(), size=size, mode="bilinear", align_corners=False)[0].numpy().astype(np.float32)


def _l2(feature: np.ndarray) -> np.ndarray:
    """Per-location channel L2 normalization, exactly as the locked native path."""
    tensor = torch.from_numpy(feature)[None]
    return F.normalize(tensor.float(), dim=1)[0].numpy().astype(np.float32)


def _labels(feature: np.ndarray) -> np.ndarray:
    return cluster_embedding_map_kmeans(
        feature, num_clusters=K, metric=METRIC, max_iterations=MAX_ITER, tolerance=TOL
    )


def _hash(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _bootstrap(values: np.ndarray, seed: int = SEED) -> dict[str, float]:
    """Byte-identical to the canonical paired-statistics implementation in
    ``run_published_protocol_reimplementation.py``."""
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAPS, dtype=np.float64)
    n = len(values)
    for start in range(0, BOOTSTRAPS, 500):
        take = min(500, BOOTSTRAPS - start)
        means[start:start + take] = values[rng.integers(0, n, size=(take, n))].mean(axis=1)
    return {"mean": float(values.mean()), "ci95_low": float(np.quantile(means, 0.025)),
            "ci95_high": float(np.quantile(means, 0.975)), "bootstrap_resamples": BOOTSTRAPS}


def _align_binary_to_reference(labels: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Permute a binary label map to maximize pixel agreement with the reference.

    Uses no ground truth: the reference is the fpn_2 prediction.  Ties in
    agreement keep the identity permutation, which preserves the fpn_2-anchored
    determinism of the consensus arm.
    """
    agree_identity = int((labels == reference).sum())
    agree_swapped = int(((1 - labels) == reference).sum())
    return labels if agree_identity >= agree_swapped else (1 - labels).astype(np.int32)


def verify_existing() -> int:
    """Non-destructive integrity check over the retained ablation artifacts.

    Loads nothing from the model or the dataset images: it re-derives every
    aggregate from the stored per-image files, re-checks the stored prediction
    hashes against the stored label maps, and re-asserts the locked primary.
    """
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
        if not condition:
            failures.append(message)

    print("FPN ablation verification (non-destructive)\n")

    summary = json.loads((OUT / "ablation_summary.json").read_text())
    inventory = json.loads((OUT / "fpn_inventory.json").read_text())

    print("pyramid inventory")
    check(inventory["canonical_shapes_chw"] == {"fpn_0": [32, 256, 256], "fpn_1": [64, 128, 128],
                                                "fpn_2": [256, 64, 64]},
          f"measured shapes {inventory['canonical_shapes_chw']}")
    check(bool(inventory["fpn_2_equals_image_embed_all_probe_images"]),
          "fpn_2 is bit-exactly image_embed")
    check(all(inventory["shapes_consistent_across_probe_images"].values()),
          "level shapes consistent across inventory probe images")
    check(all(summary["shapes_stable_across_all_253"].values()),
          "level shapes stable across all 253 evaluation images")
    check(all(v["identical"] for v in inventory["determinism_repeat_forward_pass"].values()),
          "repeat forward pass reproduces all levels bit-exactly")

    print("\nper-image files")
    blocks = {"single_native": ["A0", "A1", "A2"], "single_matched64": ["B0", "B1", "B2"],
              "concat": ["C01", "C02", "C12", "C012"], "late_consensus": ["E012"]}
    per_arm: dict[str, list[dict]] = {}
    for block, block_arms in blocks.items():
        with (OUT / f"{block}_per_image.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                per_arm.setdefault(row["arm"], []).append(row)
        for arm in block_arms:
            check(len(per_arm.get(arm, [])) == 253, f"{arm}: 253 images")

    print("\naggregates recomputed from per-image files")
    for arm, arm_rows in sorted(per_arm.items()):
        miou = float(np.mean([float(r["miou"]) for r in arm_rows]))
        ari = float(np.mean([float(r["ari"]) for r in arm_rows]))
        ok = (abs(miou - summary["arms"][arm]["mean_miou"]) < 1e-12
              and abs(ari - summary["arms"][arm]["mean_ari"]) < 1e-12)
        check(ok, f"{arm}: {miou:.6f} / {ari:.6f}")

    print("\nlocked primary fpn_2")
    b2 = {r["crop_name"]: (float(r["miou"]), float(r["ari"])) for r in per_arm["B2"]}
    b2_miou = float(np.mean([v[0] for v in b2.values()]))
    b2_ari = float(np.mean([v[1] for v in b2.values()]))
    check(round(b2_miou, 6) == LOCKED_MIOU, f"aggregate mIoU {b2_miou:.6f} == {LOCKED_MIOU}")
    check(round(b2_ari, 6) == LOCKED_ARI, f"aggregate ARI {b2_ari:.6f} == {LOCKED_ARI}")
    with LOCKED_NATIVE.open(newline="") as handle:
        locked = {r["crop_name"]: (float(r["miou"]), float(r["ari"])) for r in csv.DictReader(handle)}
    check(set(locked) == set(b2), "population matches the canonical native artifact")
    check(all(locked[k] == b2[k] for k in locked),
          "per-image equality to the canonical native artifact (exact)")
    a2 = {r["crop_name"]: float(r["miou"]) for r in per_arm["A2"]}
    check(max(abs(a2[k] - b2[k][0]) for k in a2) == 0.0, "max|A2-B2| == 0 (same computation)")

    print("\nstored prediction hashes")
    store = np.load(OUT / "label_maps" / "label_maps_64_and_native.npz")
    bad = [(r["crop_name"], arm) for arm, arm_rows in per_arm.items() for r in arm_rows
           if _hash(np.asarray(store[f"{r['crop_name']}__{arm}"], dtype=np.int32)) != r["label_sha256"]]
    check(not bad, f"all {sum(len(v) for v in per_arm.values())} label maps match their stored hash")

    print("\nprimary-arm purity")
    primary_source = (ROOT / "scripts" / "feature_clustering"
                      / "run_published_protocol_reimplementation.py").read_text()
    # The primary (native) arm must cluster the raw extracted feature directly:
    # pooling and flip averaging exist in that file only for the separately
    # reported published-protocol arms, and must not touch `native_feature`.
    check('"native": _labels(native_feature)' in primary_source,
          "primary arm clusters the raw native feature directly")
    check("native_feature = _feature(source, sample.image)" in primary_source,
          "primary native feature comes straight from FrozenSource.extract")
    # The pooled/flip arms of that file are separate, separately-reported
    # variants; what matters is that none of them feeds `native_feature`.
    check("_pool(native_feature)" not in primary_source.replace(
              "pooled_feature = _pool(native_feature)", ""),
          "pooling of the native feature is confined to the separate pooled arm")

    # Identifier-level scan (AST, so docstrings/comments/message strings cannot
    # trigger or mask it): the ablation runner must reference no smoothing,
    # pooling, or flip-averaging operation at all.
    banned = {"medfilt", "median_filter", "median_filter2d", "avg_pool", "avg_pool2d",
              "adaptive_avg_pool2d", "AvgPool2d", "uniform_filter", "gaussian_filter",
              "_flip_variant", "hflip", "vflip", "fliplr", "flipud"}
    tree = ast.parse(Path(__file__).read_text())
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.FunctionDef):
            used.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            used.update(alias.name.split(".")[-1] for alias in node.names)
    offending = sorted(used & banned)
    check(not offending, f"ablation runner references no pooling/median/flip operation {offending or ''}".strip())
    check("scipy" not in used, "ablation runner does not import scipy filtering")
    check(summary["experiment_D_equal_weight_vector_fusion"]["status"] == "NOT APPLICABLE",
          "experiment D recorded NOT APPLICABLE")

    print(f"\n{'VERIFICATION PASSED' if not failures else f'VERIFICATION FAILED ({len(failures)})'}")
    for message in failures:
        print(f"  - {message}")
    return 0 if not failures else 1


def main() -> int:
    if "--verify-existing" in sys.argv[1:]:
        return verify_existing()
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "label_maps").mkdir(parents=True, exist_ok=True)

    wanted = set(_ids())
    samples = [s for s in iter_rwtd_samples(split="all", dataset_id=str(ROOT / "datasets" / "RWTD"))
               if s.crop_name in wanted]
    if len(samples) != len(wanted):
        raise RuntimeError(f"population mismatch {len(samples)} vs {len(wanted)}")
    locked = _locked_native()
    if set(locked) != wanted:
        raise RuntimeError("locked native manifest does not match the fixed-253 ID manifest")

    extractor = build_frozen_sam_pyramid_extractor(
        model_id=MODEL_ID, device="cuda", hf_token=None, official_checkpoint_path=None
    )

    rows: list[dict] = []
    label_store: dict[str, dict[str, np.ndarray]] = {}
    pred_store: dict[str, dict[str, np.ndarray]] = {}
    shapes_seen: dict[str, set] = {}

    for index, sample in enumerate(samples, 1):
        # ONE frozen forward pass per image; every arm reads from these tensors.
        _, pyramid = extractor.extract_sam_pyramid(sample.image.convert("RGB"))
        for key in LEVELS:
            if key not in pyramid:
                raise RuntimeError(f"adapter did not expose {key}; got {sorted(pyramid)}")
            shapes_seen.setdefault(key, set()).add(tuple(int(v) for v in pyramid[key].shape))

        native_norm = {key: _l2(pyramid[key]) for key in LEVELS}
        matched_norm = {key: _l2(_align(pyramid[key], GRID)) for key in LEVELS}

        arm_features: dict[str, np.ndarray] = {}
        for arm, key in NATIVE_ARMS.items():
            arm_features[arm] = native_norm[key]
        for arm, key in MATCHED_ARMS.items():
            arm_features[arm] = matched_norm[key]
        for arm, keys in CONCAT_ARMS.items():
            stacked = np.concatenate([matched_norm[k] for k in keys], axis=0)
            # Final per-location L2 after concatenation.  The canonical cosine
            # k-means L2-normalizes rows internally, so this is mathematically
            # inert; it is applied for protocol explicitness.
            arm_features[arm] = _l2(stacked)

        row: dict[str, object] = {"crop_name": sample.crop_name, "seed": SEED}
        labels_by_arm: dict[str, np.ndarray] = {}
        preds_by_arm: dict[str, np.ndarray] = {}
        for arm, feature in arm_features.items():
            labels = _labels(feature)
            result = evaluate_probe_partition(sample=sample, coarsest_grid_label_map=labels)
            labels_by_arm[arm] = labels
            preds_by_arm[arm] = np.asarray(result.prediction_a, dtype=bool)
            row[f"{arm}_miou"] = float(result.eval_miou)
            row[f"{arm}_ari"] = float(result.eval_ari)
            row[f"{arm}_grid"] = f"{labels.shape[0]}x{labels.shape[1]}"
            row[f"{arm}_feature_channels"] = int(feature.shape[0])
            row[f"{arm}_assignment"] = result.assignment_used
            row[f"{arm}_label_sha256"] = _hash(labels.astype(np.int32))

        # E012: deterministic three-level late consensus on the matched grid,
        # anchored on the pre-existing primary representation (fpn_2 = B2).
        reference = labels_by_arm["B2"]
        votes = np.stack([
            _align_binary_to_reference(labels_by_arm["B0"], reference),
            _align_binary_to_reference(labels_by_arm["B1"], reference),
            reference,
        ], axis=0)
        vote_sum = votes.sum(axis=0)
        consensus = (vote_sum >= 2).astype(np.int32)  # 3 binary voters: no tie is possible
        if np.any(vote_sum == 1.5):  # pragma: no cover - unreachable with 3 voters
            consensus = np.where(vote_sum == 1.5, reference, consensus).astype(np.int32)
        if len(np.unique(consensus)) == 1:
            # Degenerate consensus cannot be scored by the binary evaluator; fall
            # back to the fpn_2 anchor labeling and record the event.
            consensus = reference.astype(np.int32)
            row["E012_degenerate_fallback"] = 1
        else:
            row["E012_degenerate_fallback"] = 0
        result = evaluate_probe_partition(sample=sample, coarsest_grid_label_map=consensus)
        labels_by_arm["E012"] = consensus
        preds_by_arm["E012"] = np.asarray(result.prediction_a, dtype=bool)
        row["E012_miou"] = float(result.eval_miou)
        row["E012_ari"] = float(result.eval_ari)
        row["E012_grid"] = f"{consensus.shape[0]}x{consensus.shape[1]}"
        row["E012_feature_channels"] = 0
        row["E012_assignment"] = result.assignment_used
        row["E012_label_sha256"] = _hash(consensus.astype(np.int32))

        # Fail-closed: the B2 arm must equal the locked primary per-image result.
        locked_miou, locked_ari = locked[sample.crop_name]
        if abs(row["B2_miou"] - locked_miou) > 0 or abs(row["B2_ari"] - locked_ari) > 0:
            raise RuntimeError(
                f"B2 arm diverged from the locked native primary on {sample.crop_name}: "
                f"got {row['B2_miou']!r}/{row['B2_ari']!r}, locked {locked_miou!r}/{locked_ari!r}"
            )

        rows.append(row)
        label_store[sample.crop_name] = labels_by_arm
        pred_store[sample.crop_name] = preds_by_arm
        if index % 25 == 0:
            print(f"{index}/{len(samples)}", flush=True)

    arms = list(NATIVE_ARMS) + list(MATCHED_ARMS) + list(CONCAT_ARMS) + ["E012"]

    # --- fail-closed aggregate checks -------------------------------------
    agg = {arm: (float(np.mean([r[f"{arm}_miou"] for r in rows])),
                 float(np.mean([r[f"{arm}_ari"] for r in rows]))) for arm in arms}
    if round(agg["B2"][0], 6) != LOCKED_MIOU or round(agg["B2"][1], 6) != LOCKED_ARI:
        raise RuntimeError(f"B2 aggregate {agg['B2']} != locked {LOCKED_MIOU}/{LOCKED_ARI}")
    a2_vs_b2 = max(abs(r["A2_miou"] - r["B2_miou"]) for r in rows)

    np.savez_compressed(
        OUT / "label_maps" / "label_maps_64_and_native.npz",
        **{f"{crop}__{arm}": lab.astype(np.int8)
           for crop, per_arm in label_store.items() for arm, lab in per_arm.items()},
    )

    # --- per-arm CSVs -----------------------------------------------------
    def _write_block(path_stem: str, block_arms: list[str]) -> None:
        with (OUT / f"{path_stem}_per_image.csv").open("w", newline="") as handle:
            fields = ["crop_name", "arm", "representation", "grid", "feature_channels", "miou", "ari",
                      "assignment", "label_sha256"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                for arm in block_arms:
                    writer.writerow({
                        "crop_name": row["crop_name"], "arm": arm,
                        "representation": ARM_REPRESENTATION[arm], "grid": row[f"{arm}_grid"],
                        "feature_channels": row[f"{arm}_feature_channels"],
                        "miou": row[f"{arm}_miou"], "ari": row[f"{arm}_ari"],
                        "assignment": row[f"{arm}_assignment"], "label_sha256": row[f"{arm}_label_sha256"],
                    })
        with (OUT / f"{path_stem}_summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "arm", "representation", "grid", "feature_channels", "n", "mean_miou",
                "miou_ci95_low", "miou_ci95_high", "mean_ari", "ari_ci95_low", "ari_ci95_high"])
            writer.writeheader()
            for arm in block_arms:
                miou = _bootstrap(np.array([r[f"{arm}_miou"] for r in rows]))
                ari = _bootstrap(np.array([r[f"{arm}_ari"] for r in rows]))
                writer.writerow({
                    "arm": arm, "representation": ARM_REPRESENTATION[arm], "grid": rows[0][f"{arm}_grid"],
                    "feature_channels": rows[0][f"{arm}_feature_channels"], "n": len(rows),
                    "mean_miou": miou["mean"], "miou_ci95_low": miou["ci95_low"], "miou_ci95_high": miou["ci95_high"],
                    "mean_ari": ari["mean"], "ari_ci95_low": ari["ci95_low"], "ari_ci95_high": ari["ci95_high"],
                })

    _write_block("single_native", list(NATIVE_ARMS))
    _write_block("single_matched64", list(MATCHED_ARMS))
    _write_block("concat", list(CONCAT_ARMS))
    _write_block("late_consensus", ["E012"])

    # --- paired statistics vs the locked fpn_2 primary --------------------
    comparisons = [a for a in arms if a != REFERENCE_ARM]
    with (OUT / "paired_statistics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "comparison", "arm", "representation", "reference", "n", "mean_delta_miou",
            "delta_miou_ci95_low", "delta_miou_ci95_high", "mean_delta_ari", "delta_ari_ci95_low",
            "delta_ari_ci95_high", "helped", "hurt", "tied", "bootstrap_resamples", "supported_improvement"])
        writer.writeheader()
        paired: dict[str, dict] = {}
        for arm in comparisons:
            d_miou = np.array([r[f"{arm}_miou"] - r[f"{REFERENCE_ARM}_miou"] for r in rows])
            d_ari = np.array([r[f"{arm}_ari"] - r[f"{REFERENCE_ARM}_ari"] for r in rows])
            bm, ba = _bootstrap(d_miou), _bootstrap(d_ari)
            helped = int((d_miou > 0).sum()); hurt = int((d_miou < 0).sum()); tied = int((d_miou == 0).sum())
            supported = bool(bm["ci95_low"] > 0.0)
            paired[arm] = {"miou": bm, "ari": ba, "helped": helped, "hurt": hurt, "tied": tied,
                           "supported_improvement": supported}
            writer.writerow({
                "comparison": f"{arm}_minus_fpn2", "arm": arm, "representation": ARM_REPRESENTATION[arm],
                "reference": f"{REFERENCE_ARM} (fpn_2 locked primary)", "n": len(rows),
                "mean_delta_miou": bm["mean"], "delta_miou_ci95_low": bm["ci95_low"],
                "delta_miou_ci95_high": bm["ci95_high"], "mean_delta_ari": ba["mean"],
                "delta_ari_ci95_low": ba["ci95_low"], "delta_ari_ci95_high": ba["ci95_high"],
                "helped": helped, "hurt": hurt, "tied": tied, "bootstrap_resamples": BOOTSTRAPS,
                "supported_improvement": supported,
            })

    # --- qualitative case selection (deterministic criteria) --------------
    fusion_arms = list(CONCAT_ARMS) + ["E012"]
    best_fusion = max(fusion_arms, key=lambda a: agg[a][0])
    case_a = max(rows, key=lambda r: r["B2_miou"] - r["B0_miou"])
    case_b = max(rows, key=lambda r: r["B0_miou"] - r["B2_miou"])
    case_c = max(rows, key=lambda r: r[f"{best_fusion}_miou"] - r["B2_miou"])
    case_d = min(rows, key=lambda r: max(r["B0_miou"], r["B1_miou"], r["B2_miou"])
                 - min(r["B0_miou"], r["B1_miou"], r["B2_miou"]))
    cases = [
        ("A: largest fpn_2 - fpn_0 gain", case_a),
        ("B: largest fpn_0 - fpn_2 gain", case_b),
        (f"C: largest {best_fusion} - fpn_2 gain", case_c),
        ("D: near-identical across levels", case_d),
    ]
    manifest = {
        "selection_rule": "deterministic argmax/argmin over matched-64 per-image mIoU; no hand picking",
        "best_predeclared_fusion_by_mean_miou": best_fusion,
        "cases": [{
            "criterion": title, "crop_name": row["crop_name"],
            "B0_miou": row["B0_miou"], "B1_miou": row["B1_miou"], "B2_miou": row["B2_miou"],
            f"{best_fusion}_miou": row[f"{best_fusion}_miou"],
            "label_sha256": {arm: row[f"{arm}_label_sha256"] for arm in ("B0", "B1", "B2", best_fusion)},
        } for title, row in cases],
    }
    (OUT / "qualitative_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # --- summary ----------------------------------------------------------
    summary = {
        "status": "predeclared frozen FPN level + fusion ablation",
        "population": "final matched RWTD-253 (identical manifest as the locked native primary)",
        "model_id": MODEL_ID,
        "adapter": "Sam2FrozenPyramidFeatureExtractor",
        "canonical_runner_of_primary": "scripts/feature_clustering/run_published_protocol_reimplementation.py (native arm)",
        "id_manifest_source": str(IDS_SOURCE.relative_to(ROOT)),
        "measured_shapes_chw": {k: list(next(iter(v))) for k, v in shapes_seen.items()},
        "shapes_stable_across_all_253": {k: (len(v) == 1) for k, v in shapes_seen.items()},
        "protocol": {"clusters": K, "metric": METRIC, "max_iterations": MAX_ITER, "tolerance": TOL,
                     "seed": SEED, "upsample": "nearest", "matched_grid": list(GRID),
                     "spatial_alignment": "F.interpolate bilinear align_corners=False",
                     "normalization": "per-location channel L2 (per level, then once after concat)",
                     "label_access": "evaluation_only"},
        "excluded_operations": ["median_filter", "average_pooling", "flip_averaging", "PCA",
                                "learned_projection", "learned_fusion_weights", "weight_sweep",
                                "mask_post_processing", "morphology", "CRF", "boundary_refinement"],
        "experiment_D_equal_weight_vector_fusion": {
            "status": "NOT APPLICABLE",
            "reason": "aligned FPN levels do not share a channel dimensionality (32 / 64 / 256); "
                      "equal-weight vector addition is undefined without a learned projection, "
                      "which the protocol forbids.",
        },
        "verification": {
            "B2_aggregate_miou": agg["B2"][0], "B2_aggregate_ari": agg["B2"][1],
            "locked_primary_miou": LOCKED_MIOU, "locked_primary_ari": LOCKED_ARI,
            "B2_matches_locked_per_image": True,
            "max_abs_A2_minus_B2_miou": float(a2_vs_b2),
        },
        "arms": {arm: {"representation": ARM_REPRESENTATION[arm], "grid": rows[0][f"{arm}_grid"],
                       "feature_channels": rows[0][f"{arm}_feature_channels"],
                       "mean_miou": agg[arm][0], "mean_ari": agg[arm][1]} for arm in arms},
        "paired_vs_fpn2": paired,
        "best_single_level_matched": max(["B0", "B1", "B2"], key=lambda a: agg[a][0]),
        "best_single_level_native": max(["A0", "A1", "A2"], key=lambda a: agg[a][0]),
        "best_overall_arm": max(arms, key=lambda a: agg[a][0]),
        "best_predeclared_fusion": best_fusion,
        "any_fusion_supported_improvement": any(paired[a]["supported_improvement"] for a in fusion_arms),
        "num_degenerate_consensus_fallbacks": int(sum(r["E012_degenerate_fallback"] for r in rows)),
        "runtime_seconds": time.time() - started,
    }
    (OUT / "ablation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("paired_vs_fpn2",)}, indent=2))
    print("\nPAIRED vs fpn_2:")
    for arm, stats in paired.items():
        print(f"  {arm:5s} dmIoU={stats['miou']['mean']:+.6f} "
              f"[{stats['miou']['ci95_low']:+.6f},{stats['miou']['ci95_high']:+.6f}] "
              f"dARI={stats['ari']['mean']:+.6f} "
              f"[{stats['ari']['ci95_low']:+.6f},{stats['ari']['ci95_high']:+.6f}] "
              f"h/h/t={stats['helped']}/{stats['hurt']}/{stats['tied']}")
    print("WROTE", OUT)
    return 0


ARM_REPRESENTATION = {
    "A0": "fpn_0 native", "A1": "fpn_1 native", "A2": "fpn_2 native",
    "B0": "fpn_0 -> 64x64", "B1": "fpn_1 -> 64x64", "B2": "fpn_2 (64x64, locked primary)",
    "C01": "concat(fpn_0, fpn_1) @64", "C02": "concat(fpn_0, fpn_2) @64",
    "C12": "concat(fpn_1, fpn_2) @64", "C012": "concat(fpn_0, fpn_1, fpn_2) @64",
    "E012": "late consensus(fpn_0, fpn_1, fpn_2) @64",
}


if __name__ == "__main__":
    raise SystemExit(main())
