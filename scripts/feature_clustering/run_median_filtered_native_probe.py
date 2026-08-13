#!/usr/bin/env python3
"""Run the predefined channelwise 3x3 median-filter native-grid ablation.

The fixed operation is reflection-padded, stride-one median filtering over each
feature channel's spatial 3x3 neighborhood.  It preserves [256,64,64] and is
inserted after the current runner's per-location L2 normalization; no further
feature normalization is applied before the unchanged deterministic clustering.
"""
from __future__ import annotations

import csv
import argparse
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
for p in (str(ROOT), str(FC), str(FC / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
from control_feature_probe import FrozenSource, SOURCES  # noqa: E402
from rwtd_sam3.data.rwtd import iter_rwtd_samples  # noqa: E402
from rwtd_sam3.models.sam3_coarse_vs_fine_scale_probe import cluster_embedding_map_kmeans, evaluate_probe_partition  # noqa: E402

IDS_SOURCE = ROOT / "outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv"
RECOVERY = ROOT / "results/feature_protocol_recovery"
OUT = RECOVERY / "median_filter"
GRID = (64, 64)
K = 2
MAX_ITER = 25
TOL = 1e-4
BOOTSTRAPS = 10_000


def ids() -> set[str]:
    with IDS_SOURCE.open(newline="") as h:
        got = {r["crop_name"] for r in csv.DictReader(h) if r["source"] == "sam2.1-small"}
    if len(got) != 253:
        raise RuntimeError(f"Expected 253 IDs, got {len(got)}")
    return got


def median_reflect(feature: np.ndarray, kernel: int) -> np.ndarray:
    """Apply independent odd-kernel spatial medians to CxHxW with reflection."""
    x = torch.from_numpy(np.ascontiguousarray(feature))[None]
    # F.pad reflect supplies deterministic nonzero-neighborhood boundaries and
    # unfold creates 3x3 neighborhoods independently for each channel.
    radius = kernel // 2
    padded = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    neighborhoods = padded.unfold(2, kernel, 1).unfold(3, kernel, 1)
    return neighborhoods.contiguous().view(1, feature.shape[0], 64, 64, kernel * kernel).median(dim=-1).values[0].numpy().astype(np.float32)


def bootstrap(values: np.ndarray, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed); n = len(values); estimates = np.empty(BOOTSTRAPS)
    for start in range(0, BOOTSTRAPS, 500):
        m = min(500, BOOTSTRAPS - start)
        estimates[start:start + m] = values[rng.integers(0, n, (m, n))].mean(1)
    return {"mean": float(values.mean()), "ci95_low": float(np.quantile(estimates, .025)),
            "ci95_high": float(np.quantile(estimates, .975)), "bootstrap_resamples": BOOTSTRAPS}


def overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    a = np.asarray(image.convert("RGB"), dtype=np.float32); m = np.asarray(mask, bool)
    a[m] = .52 * a[m] + .48 * np.array((220, 45, 45), dtype=np.float32)
    return Image.fromarray(np.uint8(np.clip(a, 0, 255)))


def panel(rows: list[dict], samples: dict[str, object]) -> None:
    diff = lambda r: r["median_miou"] - r["native_miou"]
    selected = [("Median helps", max(rows, key=diff)), ("Median hurts", min(rows, key=diff)),
                ("Nearest agreement", min(rows, key=lambda r: abs(diff(r))))]
    tile = 220; canvas = Image.new("RGB", (tile * 4, (tile + 28) * 3), "white"); draw = ImageDraw.Draw(canvas)
    manifest = []
    for yidx, (title, row) in enumerate(selected):
        s = samples[row["crop_name"]]; y = yidx * (tile + 28) + 28
        draw.text((2, y - 25), f"{title}: {row['crop_name']} | median-native={diff(row):+.4f}", fill="black")
        ims = [s.image.convert("RGB"), overlay(s.image, s.texture_a_mask), overlay(s.image, row["native_prediction_a"]), overlay(s.image, row["median_prediction_a"])]
        for xidx, im in enumerate(ims): canvas.paste(im.resize((tile, tile)), (xidx * tile, y))
        manifest.append({"category": title, "crop_name": row["crop_name"], "native_miou": row["native_miou"], "median_miou": row["median_miou"]})
    canvas.save(OUT / "qualitative_median_differences.png")
    (OUT / "qualitative_median_differences.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--kernel", type=int, choices=(3, 5), default=3); args = parser.parse_args()
    kernel = args.kernel; out = OUT if kernel == 3 else OUT / "median5_sensitivity"
    started = time.time(); out.mkdir(parents=True, exist_ok=True)
    wanted = ids(); sample_list = [s for s in iter_rwtd_samples(split="all", dataset_id=str(ROOT / "datasets/RWTD")) if s.crop_name in wanted]
    if len(sample_list) != 253: raise RuntimeError("Population mismatch")
    src = FrozenSource("sam2.1-small", SOURCES["sam2.1-small"], "cuda", 0, GRID)
    saved = out / "predictions"; saved.mkdir(exist_ok=True); rows = []
    for index, s in enumerate(sample_list, 1):
        native = src.extract(s.image.convert("RGB"))
        if native.shape != (256, 64, 64): raise RuntimeError(f"Bad native shape {native.shape}")
        median = median_reflect(native, kernel)
        native_labels = cluster_embedding_map_kmeans(native, num_clusters=K, metric="cosine", max_iterations=MAX_ITER, tolerance=TOL)
        median_labels = cluster_embedding_map_kmeans(median, num_clusters=K, metric="cosine", max_iterations=MAX_ITER, tolerance=TOL)
        nr = evaluate_probe_partition(sample=s, coarsest_grid_label_map=native_labels)
        mr = evaluate_probe_partition(sample=s, coarsest_grid_label_map=median_labels)
        Image.fromarray((np.asarray(mr.prediction_a, np.uint8) * 255)).save(saved / f"{s.crop_name}.png")
        rows.append({"crop_name": s.crop_name, "native_miou": float(nr.eval_miou), "native_ari": float(nr.eval_ari),
                     "median_miou": float(mr.eval_miou), "median_ari": float(mr.eval_ari),
                     "native_prediction_a": nr.prediction_a, "median_prediction_a": mr.prediction_a})
        if index % 20 == 0: print(f"{index}/253", flush=True)
    plain = [{k: v for k, v in r.items() if not k.endswith("prediction_a")} for r in rows]
    with (out / "median_filter_per_image.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(plain[0])); w.writeheader(); w.writerows(plain)
    summary = {"implementation": {"operation": "per-channel spatial median", "kernel": [kernel,kernel], "stride": [1,1],
                "boundary": f"torch.nn.functional.pad(mode=reflect, pad={kernel // 2})", "input_shape_chw": [256,64,64], "output_shape_chw": [256,64,64],
                "ordering": "current FrozenSource per-location channel-L2 -> reflect-padded channelwise median -> unchanged deterministic cosine K=2; no post-filter normalization"},
               "population": "final matched RWTD-253", "runtime_seconds": time.time()-started,
               "native": {"miou": bootstrap(np.array([r['native_miou'] for r in rows])), "ari": bootstrap(np.array([r['native_ari'] for r in rows]))},
               "median3": {"miou": bootstrap(np.array([r['median_miou'] for r in rows])), "ari": bootstrap(np.array([r['median_ari'] for r in rows]))},
               "paired_median_minus_native": {"miou": bootstrap(np.array([r['median_miou']-r['native_miou'] for r in rows])), "ari": bootstrap(np.array([r['median_ari']-r['native_ari'] for r in rows]))}}
    deltas = np.array([r['median_miou']-r['native_miou'] for r in rows]); summary["help_hurt_tied"] = {"helped": int((deltas>0).sum()), "hurt": int((deltas<0).sum()), "tied": int((deltas==0).sum())}
    (out / "median_filter_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if kernel == 3: panel(rows, {s.crop_name:s for s in sample_list})
    print(json.dumps(summary, indent=2)); return 0

if __name__ == "__main__": raise SystemExit(main())
