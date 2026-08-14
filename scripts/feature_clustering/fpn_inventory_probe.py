#!/usr/bin/env python3
"""Measure the actual frozen SAM2.1-small pyramid exposed by the adapter.

Section-1 audit for the FPN level ablation: no assumptions about the number,
names, shapes, or ordering of levels, and an explicit check of whether the
adapter's ``fpn_2`` is bit-identical to the predictor's ``image_embed``.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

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

MODEL_ID = SOURCES["sam2.1-small"]
OUT = ROOT / "results" / "feature_protocol_recovery" / "fpn_ablation"
IDS_SOURCE = ROOT / "outputs" / "rebuttal" / "feature_probe_controls_rwtd_fixed253" / "per_sample_metrics.csv"
N_PROBE = 5


def _ids() -> list[str]:
    import csv

    with IDS_SOURCE.open(newline="") as handle:
        ids = [row["crop_name"] for row in csv.DictReader(handle) if row["source"] == "sam2.1-small"]
    if len(ids) != 253 or len(set(ids)) != 253:
        raise RuntimeError(f"Expected 253 unique current IDs, got {len(ids)} / {len(set(ids))}.")
    return ids


def _hash(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = set(_ids())
    samples = [s for s in iter_rwtd_samples(split="all", dataset_id=str(ROOT / "datasets" / "RWTD"))
               if s.crop_name in wanted]
    if len(samples) != len(wanted):
        raise RuntimeError(f"population mismatch {len(samples)} vs {len(wanted)}")

    extractor = build_frozen_sam_pyramid_extractor(
        model_id=MODEL_ID, device="cuda", hf_token=None, official_checkpoint_path=None
    )

    per_image = []
    for sample in samples[:N_PROBE]:
        image_size, pyramid = extractor.extract_sam_pyramid(sample.image.convert("RGB"))
        # Raw predictor features from the very same forward pass, for alias checking.
        raw = extractor._predictor_bundle[1]._features
        raw_shapes = {
            "image_embed": [int(v) for v in raw["image_embed"].shape],
            "high_res_feats_0": [int(v) for v in raw["high_res_feats"][0].shape],
            "high_res_feats_1": [int(v) for v in raw["high_res_feats"][1].shape],
        }
        image_embed_np = raw["image_embed"][0].detach().cpu().float().numpy().astype(np.float32)
        entry = {
            "crop_name": sample.crop_name,
            "image_size_hw": [int(image_size[0]), int(image_size[1])],
            "raw_predictor_shapes": raw_shapes,
            "raw_dtypes": {
                "image_embed": str(raw["image_embed"].dtype),
                "high_res_feats_0": str(raw["high_res_feats"][0].dtype),
                "high_res_feats_1": str(raw["high_res_feats"][1].dtype),
            },
            "raw_devices": {"image_embed": str(raw["image_embed"].device)},
            "levels": {},
            "fpn_2_equals_image_embed": bool(np.array_equal(pyramid["fpn_2"], image_embed_np)),
        }
        for key in sorted(pyramid):
            tensor = pyramid[key]
            c, h, w = (int(v) for v in tensor.shape)
            entry["levels"][key] = {
                "channels": c,
                "height": h,
                "width": w,
                "num_spatial_vectors": h * w,
                "dtype": str(tensor.dtype),
                "device": "numpy(cpu)",
                "native_stride_vs_1024_input": round(1024 / h, 6),
                "native_scale_vs_image": [round(h / int(image_size[0]), 6), round(w / int(image_size[1]), 6)],
                "sha256": _hash(tensor),
            }
        per_image.append(entry)

    # Determinism: re-extract the first probe image and compare hashes.
    repeat_sample = samples[0]
    _, pyramid_repeat = extractor.extract_sam_pyramid(repeat_sample.image.convert("RGB"))
    determinism = {
        key: {
            "first_sha256": per_image[0]["levels"][key]["sha256"],
            "repeat_sha256": _hash(pyramid_repeat[key]),
            "identical": _hash(pyramid_repeat[key]) == per_image[0]["levels"][key]["sha256"],
        }
        for key in sorted(pyramid_repeat)
    }

    shape_sets = {}
    for entry in per_image:
        for key, meta in entry["levels"].items():
            shape_sets.setdefault(key, set()).add((meta["channels"], meta["height"], meta["width"]))
    consistent = {k: (len(v) == 1) for k, v in shape_sets.items()}

    inventory = {
        "model_id": MODEL_ID,
        "adapter": "Sam2FrozenPyramidFeatureExtractor",
        "adapter_module": "rwtd_sam3.models.frozen_sam_pyramid_extractor",
        "feature_source": "sam2_predictor_features(image_embed+high_res_feats)",
        "device": "cuda",
        "num_probe_images": N_PROBE,
        "keys_returned": sorted(per_image[0]["levels"]),
        "num_levels": len(per_image[0]["levels"]),
        "shapes_consistent_across_probe_images": consistent,
        "canonical_shapes_chw": {
            k: list(next(iter(v))) for k, v in shape_sets.items()
        },
        "fpn_2_equals_image_embed_all_probe_images": all(e["fpn_2_equals_image_embed"] for e in per_image),
        "determinism_repeat_forward_pass": determinism,
        "per_image": per_image,
        "channel_dims_equal_across_levels": len({tuple(v)[0][0] for v in shape_sets.values()}) == 1,
    }
    (OUT / "fpn_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({k: v for k, v in inventory.items() if k != "per_image"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
