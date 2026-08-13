#!/usr/bin/env python3
"""Compare native and paper-specified pooled feature probes on final RWTD-253.

This is a *published-protocol reimplementation*, not a claim to reproduce the
unretained arXiv executable.  It uses the final SAM2.1-small backbone, final
matched-253 ID set, and the current permutation-invariant evaluator.  The
pooled branches preserve the published operation literally: L2-normalize each
coarsest feature map, average-pool with kernel/stride 3 and default zero
padding, L2-normalize pooled vectors, then apply the shared deterministic
cosine K=2 clustering.  Flip averaging is the archived auxiliary procedure:
identity/hflip/vflip/hvflip features are unflipped, averaged before pooling,
and L2-normalized before the same pooling/clustering operation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
FC = ROOT / "scripts" / "feature_clustering"
for path in (str(ROOT), str(FC), str(FC / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from control_feature_probe import FrozenSource, SOURCES  # noqa: E402
from rwtd_sam3.data.rwtd import iter_rwtd_samples  # noqa: E402
from rwtd_sam3.models.sam3_coarse_vs_fine_scale_probe import (  # noqa: E402
    cluster_embedding_map_kmeans,
    evaluate_probe_partition,
    upsample_label_map_to_image,
)

MODEL_ID = SOURCES["sam2.1-small"]
GRID = (64, 64)
KERNEL = 3
STRIDE = 3
K = 2
MAX_ITER = 25
TOL = 1e-4
SEED = 0
BOOTSTRAPS = 10_000
OUT = ROOT / "results" / "feature_protocol_recovery"
IDS_SOURCE = ROOT / "outputs" / "rebuttal" / "feature_probe_controls_rwtd_fixed253" / "per_sample_metrics.csv"


def _ids() -> list[str]:
    with IDS_SOURCE.open(newline="") as handle:
        ids = [row["crop_name"] for row in csv.DictReader(handle) if row["source"] == "sam2.1-small"]
    if len(ids) != 253 or len(set(ids)) != 253:
        raise RuntimeError(f"Expected 253 unique current IDs, got {len(ids)} / {len(set(ids))}.")
    return ids


def _feature(source: FrozenSource, image: Image.Image) -> np.ndarray:
    feature = source.extract(image.convert("RGB"))
    if tuple(feature.shape) != (256, 64, 64):
        raise RuntimeError(f"Expected current SAM2.1 fpn_2 [256,64,64], got {tuple(feature.shape)}")
    return feature.astype(np.float32, copy=False)


def _pool(feature: np.ndarray) -> np.ndarray:
    pooled = F.avg_pool2d(torch.from_numpy(feature)[None], kernel_size=KERNEL, stride=STRIDE)
    return F.normalize(pooled.float(), dim=1)[0].cpu().numpy().astype(np.float32)


def _labels(feature: np.ndarray) -> np.ndarray:
    return cluster_embedding_map_kmeans(feature, num_clusters=K, metric="cosine", max_iterations=MAX_ITER, tolerance=TOL)


def _hflip_image(image: Image.Image) -> Image.Image:
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def _vflip_image(image: Image.Image) -> Image.Image:
    return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)


def _flip_variant(source: FrozenSource, image: Image.Image) -> np.ndarray:
    transforms = (("identity", lambda x: x), ("hflip", _hflip_image), ("vflip", _vflip_image),
                  ("hvflip", lambda x: _vflip_image(_hflip_image(x))))
    aligned = []
    for name, transform in transforms:
        feature = _feature(source, transform(image))
        if "hflip" in name:
            feature = feature[:, :, ::-1].copy()
        if "vflip" in name:
            feature = feature[:, ::-1, :].copy()
        aligned.append(feature)
    # `FrozenSource.extract` has already normalized every extracted map, exactly
    # like the current native runner.  Historical code normalizes the aligned mean.
    mean_feature = np.mean(np.stack(aligned, axis=0), axis=0, dtype=np.float32)
    mean_feature = F.normalize(torch.from_numpy(mean_feature)[None], dim=1)[0].numpy().astype(np.float32)
    return _pool(mean_feature)


def _bootstrap(values: np.ndarray, seed: int = SEED) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAPS, dtype=np.float64)
    n = len(values)
    for start in range(0, BOOTSTRAPS, 500):
        take = min(500, BOOTSTRAPS - start)
        means[start:start + take] = values[rng.integers(0, n, size=(take, n))].mean(axis=1)
    return {"mean": float(values.mean()), "ci95_low": float(np.quantile(means, 0.025)),
            "ci95_high": float(np.quantile(means, 0.975)), "bootstrap_resamples": BOOTSTRAPS}


def _save_mask(mask: np.ndarray, path: Path) -> None:
    Image.fromarray((np.asarray(mask, dtype=np.uint8) * 255)).save(path)


def _overlay(image: Image.Image, mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    arr[np.asarray(mask, dtype=bool)] = 0.52 * arr[np.asarray(mask, dtype=bool)] + 0.48 * np.asarray(color)
    return Image.fromarray(np.uint8(np.clip(arr, 0, 255)))


def _panel(rows: list[dict], samples: dict[str, object]) -> None:
    choices = [
        ("Pooling helps", max(rows, key=lambda x: x["pooled_miou"] - x["native_miou"])),
        ("Pooling hurts", min(rows, key=lambda x: x["pooled_miou"] - x["native_miou"])),
        ("Flip helps", max(rows, key=lambda x: x["flip_miou"] - x["pooled_miou"])),
        ("Flip hurts", min(rows, key=lambda x: x["flip_miou"] - x["pooled_miou"])),
    ]
    tile = 180
    canvas = Image.new("RGB", (tile * 5, (tile + 28) * 4), "white")
    draw = ImageDraw.Draw(canvas)
    for row_index, (title, row) in enumerate(choices):
        sample = samples[row["crop_name"]]
        images = [sample.image.convert("RGB"), _overlay(sample.image, sample.texture_a_mask, (220, 45, 45)),
                  _overlay(sample.image, row["native_prediction_a"], (220, 45, 45)),
                  _overlay(sample.image, row["pooled_prediction_a"], (220, 45, 45)),
                  _overlay(sample.image, row["flip_prediction_a"], (220, 45, 45))]
        y = row_index * (tile + 28) + 28
        draw.text((2, y - 25), f"{title}: {row['crop_name']} | pooled-native={row['pooled_miou']-row['native_miou']:+.4f}; flip-pooled={row['flip_miou']-row['pooled_miou']:+.4f}", fill="black")
        for col, im in enumerate(images):
            canvas.paste(im.resize((tile, tile)), (col * tile, y))
    canvas.save(OUT / "qualitative_pooling_flip_differences.png")
    (OUT / "qualitative_pooling_flip_differences.json").write_text(json.dumps(
        [{"category": title, "crop_name": row["crop_name"], "native_miou": row["native_miou"],
          "pooled_miou": row["pooled_miou"], "flip_miou": row["flip_miou"]} for title, row in choices], indent=2) + "\n")


def main() -> int:
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    mask_dirs = {name: OUT / "predictions" / name for name in ("native", "published_pooled", "published_pooled_flip")}
    for directory in mask_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    wanted = set(_ids())
    samples_list = [sample for sample in iter_rwtd_samples(split="all", dataset_id=str(ROOT / "datasets" / "RWTD"))
                    if sample.crop_name in wanted]
    if len(samples_list) != len(wanted):
        raise RuntimeError(f"Current population mismatch: {len(samples_list)} samples for {len(wanted)} IDs")
    samples = {sample.crop_name: sample for sample in samples_list}
    source = FrozenSource("sam2.1-small", MODEL_ID, "cuda", SEED, GRID)
    rows: list[dict] = []
    for i, sample in enumerate(samples_list, 1):
        native_feature = _feature(source, sample.image)
        pooled_feature = _pool(native_feature)
        flip_feature = _flip_variant(source, sample.image)
        variants = {"native": _labels(native_feature), "published_pooled": _labels(pooled_feature),
                    "published_pooled_flip": _labels(flip_feature)}
        values: dict[str, object] = {"crop_name": sample.crop_name, "native_feature_shape": "256x64x64",
                                     "pooled_feature_shape": "256x21x21", "seed": SEED}
        for name, labels in variants.items():
            result = evaluate_probe_partition(sample=sample, coarsest_grid_label_map=labels)
            prefix = {"native": "native", "published_pooled": "pooled", "published_pooled_flip": "flip"}[name]
            values[f"{prefix}_miou"] = float(result.eval_miou)
            values[f"{prefix}_ari"] = float(result.eval_ari)
            values[f"{prefix}_grid"] = f"{labels.shape[0]}x{labels.shape[1]}"
            values[f"{prefix}_assignment"] = result.assignment_used
            values[f"{prefix}_prediction_a"] = result.prediction_a
            _save_mask(result.prediction_a, mask_dirs[name] / f"{sample.crop_name}.png")
        rows.append(values)
        if i % 10 == 0:
            print(f"{i}/{len(samples_list)}", flush=True)
    plain_rows = [{k: v for k, v in row.items() if not k.endswith("_prediction_a")} for row in rows]
    fields = list(plain_rows[0])
    with (OUT / "published_protocol_comparison_per_image.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(plain_rows)
    for name, prefix in (("native_grid", "native"), ("published_pooled", "pooled"), ("published_pooled_flip", "flip")):
        with (OUT / f"{name}_per_image.csv").open("w", newline="") as handle:
            subset = [{"crop_name": row["crop_name"], "miou": row[f"{prefix}_miou"], "ari": row[f"{prefix}_ari"],
                       "grid": row[f"{prefix}_grid"], "assignment": row[f"{prefix}_assignment"]} for row in rows]
            writer = csv.DictWriter(handle, fieldnames=list(subset[0])); writer.writeheader(); writer.writerows(subset)
    result_summary = {"status": "published-protocol reimplementation; not historical-executable reproduction",
                      "population": "final matched RWTD-253 recovered from current retained per-image output",
                      "model_id": MODEL_ID, "native_shape_chw": [256, 64, 64],
                      "pooling": {"type": "avg_pool2d", "kernel_size": 3, "stride": 3, "padding": 0,
                                  "pooled_shape_chw": [256, 21, 21]},
                      "normalization": "L2 across channels before pooling and after pooling; flip mean also L2-normalized before pooling",
                      "flip": "identity+hflip+vflip+hvflip, feature maps unflipped and averaged before pooling",
                      "clustering": {"k": 2, "metric": "cosine", "max_iterations": MAX_ITER, "tolerance": TOL,
                                     "implementation": "shared deterministic_kmeans"}, "runtime_seconds": time.time() - started,
                      "variants": {}, "paired": {}}
    for name, prefix in (("native_grid", "native"), ("published_pooled", "pooled"), ("published_pooled_flip", "flip")):
        result_summary["variants"][name] = {"miou": _bootstrap(np.array([r[f"{prefix}_miou"] for r in rows])),
                                             "ari": _bootstrap(np.array([r[f"{prefix}_ari"] for r in rows]))}
    for name, left, right in (("pooled_minus_native", "pooled", "native"),
                              ("flip_minus_native", "flip", "native"), ("flip_minus_pooled", "flip", "pooled")):
        result_summary["paired"][name] = {"miou": _bootstrap(np.array([r[f"{left}_miou"] - r[f"{right}_miou"] for r in rows])),
                                           "ari": _bootstrap(np.array([r[f"{left}_ari"] - r[f"{right}_ari"] for r in rows]))}
    (OUT / "published_protocol_comparison_summary.json").write_text(json.dumps(result_summary, indent=2) + "\n")
    _panel(rows, samples)
    print(json.dumps(result_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
