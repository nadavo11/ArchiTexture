#!/usr/bin/env python3
"""STLD dataset adapter -- the ONLY STLD-specific code permitted by the admission rule.

This module exposes the canonical STLD benchmark through the same interface the frozen
RWTD analysis already consumes. It does exactly four things:

  1. enumerate the canonical STLD images and their two-region label maps;
  2. hash them into a stable population manifest;
  3. hand each image to the frozen probe as a PIL RGB image, unmodified;
  4. expose the two GT regions in the representation the unified evaluator already uses.

It deliberately does NOT:
  * resize, crop, normalize, filter, or otherwise preprocess the image -- whatever
    preprocessing happens is whatever the frozen RWTD method performs internally after
    image loading;
  * apply the historical STLD foreground/background convention to steer the method;
  * construct candidates, thresholds, priors, or masks of any kind;
  * reduce the population (all 200 canonical images are always returned).

Ground truth is loaded by calling the released upstream loader
``eval_no_agg_masks.load_gt_masks_as_instances`` unmodified on STLD's label directory.
STLD label maps are two-valued (0 / 255), disjoint, tiling, 256x256, with no ignore
class -- structurally identical to RWTD ground truth -- so no conversion is required.
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502/TextureSAM_upstream_20260303"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

STLD_ROOT = ROOT / "datasets/STLD"
STLD_IMAGES = STLD_ROOT / "images"
STLD_LABELS = STLD_ROOT / "labels"
EXPECTED_N_IMAGES = 200
EXPECTED_N_REGIONS = 400


@dataclass
class StldSample:
    """Duck-typed to the attributes the frozen probe reads off an RwtdSample."""

    crop_name: str
    image: Image.Image
    texture_a_mask: np.ndarray
    texture_b_mask: np.ndarray

    @property
    def height(self) -> int:
        return int(self.texture_a_mask.shape[0])

    @property
    def width(self) -> int:
        return int(self.texture_a_mask.shape[1])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def population_ids() -> list[str]:
    """The canonical full STLD population, in stable numeric order. Never subset."""
    ids = sorted((p.stem for p in STLD_IMAGES.glob("*.png")), key=int)
    assert len(ids) == EXPECTED_N_IMAGES, f"expected {EXPECTED_N_IMAGES} STLD images, got {len(ids)}"
    for i in ids:
        assert (STLD_LABELS / f"{i}.png").exists(), f"STLD image {i} has no label map"
    return ids


def load_gt() -> dict:
    """GT via the released upstream loader, unmodified, on STLD's label directory."""
    import eval_no_agg_masks as released

    gt = released.load_gt_masks_as_instances(str(STLD_LABELS))
    assert len(gt) == EXPECTED_N_IMAGES, f"expected {EXPECTED_N_IMAGES} GT maps, got {len(gt)}"
    for name, regions in gt.items():
        assert len(regions) == 2, f"STLD {name}: expected 2 regions, got {len(regions)}"
        a, b = regions[0][1], regions[1][1]
        assert np.logical_or(a, b).all(), f"STLD {name}: GT does not tile the image"
        assert not np.logical_and(a, b).any(), f"STLD {name}: GT regions overlap"
    return gt


def iter_stld_samples() -> Iterator[StldSample]:
    """Stream the full STLD population. Images are loaded and RGB-converted only."""
    gt = load_gt()
    for image_id in population_ids():
        regions = gt[image_id]
        image = Image.open(STLD_IMAGES / f"{image_id}.png").convert("RGB")
        yield StldSample(
            crop_name=image_id,
            image=image,
            texture_a_mask=np.asarray(regions[0][1], dtype=bool),
            texture_b_mask=np.asarray(regions[1][1], dtype=bool),
        )


def write_population_manifest(out_csv: Path) -> dict:
    """Write the canonical full-STLD manifest with per-file SHA-256."""
    import csv

    ids = population_ids()
    rows = []
    for image_id in ids:
        img_p = STLD_IMAGES / f"{image_id}.png"
        lab_p = STLD_LABELS / f"{image_id}.png"
        rows.append({
            "image_id": image_id,
            "image_path": str(img_p.relative_to(ROOT)),
            "image_sha256": sha256_file(img_p),
            "label_path": str(lab_p.relative_to(ROOT)),
            "label_sha256": sha256_file(lab_p),
        })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    digest = hashlib.sha256(
        "".join(f"{r['image_id']}:{r['image_sha256']}:{r['label_sha256']}\n" for r in rows).encode()
    ).hexdigest()
    return {"n_images": len(rows), "n_regions": 2 * len(rows),
            "population_digest_sha256": digest}


if __name__ == "__main__":
    info = write_population_manifest(
        ROOT / "artifact/results/stld_zero_adaptation_audit/STLD_population_manifest.csv"
    )
    print(info)
