#!/usr/bin/env python3
"""Render the FPN-level ablation qualitative panel from stored ablation artifacts.

Reads the deterministic case selection in ``qualitative_manifest.json`` and the
stored 64x64 cluster label maps, so the figure is regenerated from the recorded
run rather than a fresh forward pass.  Overlay styling matches the locked native
visualizer exactly (label_rgb red/blue + white boundary, 0.4/0.6 blend).
"""
from __future__ import annotations

import csv
import json
import sys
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

from rwtd_sam3.data.rwtd import iter_rwtd_samples  # noqa: E402

OUT = ROOT / "results" / "feature_protocol_recovery" / "fpn_ablation"
DIRECT = "cluster_0->texture_a,cluster_1->texture_b"
TILE = 200


def boundary(labels: np.ndarray) -> np.ndarray:
    edge = np.zeros_like(labels, dtype=bool)
    edge[1:] |= labels[1:] != labels[:-1]
    edge[:-1] |= labels[:-1] != labels[1:]
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return edge


def label_rgb(labels: np.ndarray) -> np.ndarray:
    rgb = np.where(labels[..., None].astype(bool), (55, 120, 235), (230, 56, 70)).astype(np.uint8)
    rgb[boundary(labels)] = (255, 255, 255)
    return rgb


def blend(image: np.ndarray, visual: np.ndarray) -> np.ndarray:
    return np.uint8(np.clip(0.4 * image.astype(np.float32) + 0.6 * visual.astype(np.float32), 0, 255))


def upsample_labels(labels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    tensor = torch.from_numpy(labels.astype(np.float32))[None, None]
    return F.interpolate(tensor, size=size, mode="nearest")[0, 0].numpy().astype(np.int32)


def main() -> int:
    manifest = json.loads((OUT / "qualitative_manifest.json").read_text())
    best_fusion = manifest["best_predeclared_fusion_by_mean_miou"]
    panel_arms = ["B0", "B1", "B2", best_fusion]

    assignments: dict[tuple[str, str], str] = {}
    metrics: dict[tuple[str, str], float] = {}
    for stem in ("single_matched64", "concat", "late_consensus"):
        path = OUT / f"{stem}_per_image.csv"
        if not path.exists():
            continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                assignments[(row["crop_name"], row["arm"])] = row["assignment"]
                metrics[(row["crop_name"], row["arm"])] = float(row["miou"])

    store = np.load(OUT / "label_maps" / "label_maps_64_and_native.npz")
    wanted = {case["crop_name"] for case in manifest["cases"]}
    samples = {s.crop_name: s for s in iter_rwtd_samples(split="all", dataset_id=str(ROOT / "datasets" / "RWTD"))
               if s.crop_name in wanted}

    titles = ["Input", "GT", "fpn_0 (64)", "fpn_1 (64)", "fpn_2 (64)", f"{best_fusion} fusion"]
    canvas = Image.new("RGB", (TILE * 6, (TILE + 26) * len(manifest["cases"]) + 22), "white")
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(titles):
        draw.text((col * TILE + 4, 6), title, fill="black")

    for row_index, case in enumerate(manifest["cases"]):
        crop = case["crop_name"]
        sample = samples[crop]
        image = np.asarray(sample.image.convert("RGB"), dtype=np.uint8)
        size = (image.shape[0], image.shape[1])
        gt = np.where(np.asarray(sample.texture_a_mask, dtype=bool), 0, 1).astype(np.int32)
        tiles = [Image.fromarray(image), Image.fromarray(blend(image, label_rgb(gt)))]
        for arm in panel_arms:
            labels = np.asarray(store[f"{crop}__{arm}"], dtype=np.int32)
            if assignments[(crop, arm)] != DIRECT:
                labels = 1 - labels
            tiles.append(Image.fromarray(blend(image, label_rgb(upsample_labels(labels, size)))))
        y = 22 + row_index * (TILE + 26)
        caption = (f"{case['criterion']} | id={crop} | "
                   + " ".join(f"{a}={metrics[(crop, a)]:.3f}" for a in panel_arms))
        draw.text((4, y + TILE + 6), caption, fill="black")
        for col, tile in enumerate(tiles):
            canvas.paste(tile.resize((TILE, TILE)), (col * TILE, y))

    path = OUT / "fpn_ablation_qualitative_panel.png"
    canvas.save(path)
    print("WROTE", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
