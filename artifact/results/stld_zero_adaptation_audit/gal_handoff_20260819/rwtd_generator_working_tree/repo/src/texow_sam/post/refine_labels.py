from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import median_filter


def relabel_consecutive(label_map: np.ndarray) -> np.ndarray:
    uniq = np.unique(label_map)
    mapping = {int(v): i for i, v in enumerate(uniq.tolist())}
    out = np.zeros_like(label_map, dtype=np.int32)
    for old, new in mapping.items():
        out[label_map == old] = new
    return out


def _majority_neighbor(label_map: np.ndarray, component_mask: np.ndarray) -> int:
    kernel = np.ones((3, 3), dtype=np.uint8)
    dil = cv2.dilate(component_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    border = np.logical_and(dil, ~component_mask)
    vals = label_map[border]
    vals = vals[vals >= 0]
    if vals.size == 0:
        vals = label_map[~component_mask]
    if vals.size == 0:
        return 0
    uniq, cnt = np.unique(vals, return_counts=True)
    return int(uniq[np.argmax(cnt)])


def remove_small_components(label_map: np.ndarray, min_component_area: int = 200) -> np.ndarray:
    out = label_map.astype(np.int32).copy()
    labels = np.unique(out)

    for lab in labels.tolist():
        if lab < 0:
            continue
        binary = (out == lab).astype(np.uint8)
        n, comp = cv2.connectedComponents(binary)
        for cid in range(1, n):
            cm = comp == cid
            if int(cm.sum()) >= min_component_area:
                continue
            repl = _majority_neighbor(out, cm)
            out[cm] = repl

    return relabel_consecutive(out)


def smooth_label_boundaries(label_map: np.ndarray, kernel: int = 3) -> np.ndarray:
    if kernel <= 1:
        return label_map.astype(np.int32)
    if kernel % 2 == 0:
        kernel += 1
    sm = median_filter(label_map.astype(np.int32), size=kernel)
    return sm.astype(np.int32)


def refine_label_map(label_map: np.ndarray, min_component_area: int = 200, smooth_kernel: int = 3) -> np.ndarray:
    out = remove_small_components(label_map, min_component_area=min_component_area)
    out = smooth_label_boundaries(out, kernel=smooth_kernel)
    out = remove_small_components(out, min_component_area=min_component_area)
    return relabel_consecutive(out)
