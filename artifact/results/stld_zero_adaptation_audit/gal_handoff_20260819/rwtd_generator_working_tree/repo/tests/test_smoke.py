from __future__ import annotations

import numpy as np

from texow_sam.post.aggregate_to_binary import default_binary_from_labels
from texow_sam.post.labels_to_edges import labels_to_edges
from texow_sam.post.refine_labels import refine_label_map
from texow_sam.pipelines.run_rwtd_inference import _baseline_multik


def _synthetic_texture_image(h: int = 192, w: int = 256) -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Left half: oriented stripes
    xs = np.arange(w // 2)
    stripe = ((np.sin(xs / 3.0) + 1.0) * 0.5 * 255.0).astype(np.uint8)
    left = np.tile(stripe[None, :], (h, 1))
    img[:, : w // 2, 0] = left
    img[:, : w // 2, 1] = (0.4 * left).astype(np.uint8)
    img[:, : w // 2, 2] = (255 - left)

    # Right half: random granular texture
    noise = rng.normal(loc=130, scale=45, size=(h, w - w // 2, 3))
    img[:, w // 2 :, :] = np.clip(noise, 0, 255).astype(np.uint8)
    return img


def test_baseline_multik_smoke() -> None:
    cfg = {
        "runtime": {"seed": 42},
        "inference": {"edges": {"thin": True}},
        "baseline": {
            "superpixels": {"n_segments": 180, "compactness": 8.0, "sigma": 1.0},
            "multik": {"k_min": 2, "k_max": 4, "edge_threshold": 0.45},
        },
    }

    img = _synthetic_texture_image()
    labels, edges, _ = _baseline_multik(img, cfg)
    labels = refine_label_map(labels, min_component_area=40, smooth_kernel=3)
    edges = labels_to_edges(labels, thin=True)
    binary = default_binary_from_labels(labels)

    assert int(edges.sum()) > 0, "Edges should be non-empty"
    assert int(binary.sum()) > 0, "Binary mask should be non-empty"
