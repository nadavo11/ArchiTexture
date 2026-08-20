from __future__ import annotations

import numpy as np


def labels_to_edges(label_map: np.ndarray, thin: bool = True) -> np.ndarray:
    h, w = label_map.shape
    e = np.zeros((h, w), dtype=np.uint8)

    dv = label_map[:-1, :] != label_map[1:, :]
    dh = label_map[:, :-1] != label_map[:, 1:]

    e[:-1, :][dv] = 1
    e[1:, :][dv] = 1
    e[:, :-1][dh] = 1
    e[:, 1:][dh] = 1

    if thin:
        try:
            from skimage.morphology import thin as sk_thin

            e = sk_thin(e > 0).astype(np.uint8)
        except Exception:
            pass
    return e.astype(np.uint8)


def edge_prob_to_binary(edge_prob: np.ndarray, threshold: float = 0.5, thin: bool = True) -> np.ndarray:
    e = (edge_prob >= threshold).astype(np.uint8)
    if thin:
        try:
            from skimage.morphology import thin as sk_thin

            e = sk_thin(e > 0).astype(np.uint8)
        except Exception:
            pass
    return e
