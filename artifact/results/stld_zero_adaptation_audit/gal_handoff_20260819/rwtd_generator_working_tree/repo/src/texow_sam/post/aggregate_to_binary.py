from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from texow_sam.utils.metrics import iou_binary


@dataclass
class GreedyResult:
    mask: np.ndarray
    selected_labels: list[int]
    iou: float


def greedy_aggregate_labels(label_map: np.ndarray, target_mask: np.ndarray) -> GreedyResult:
    target = target_mask.astype(np.uint8)
    labels = [int(x) for x in np.unique(label_map).tolist() if int(x) >= 0]

    current = np.zeros_like(target, dtype=np.uint8)
    selected: list[int] = []
    current_iou = iou_binary(current, target)

    remaining = set(labels)
    while remaining:
        best_lab = None
        best_iou = current_iou

        for lab in list(remaining):
            cand = np.logical_or(current > 0, label_map == lab).astype(np.uint8)
            sc = iou_binary(cand, target)
            if sc > best_iou + 1e-12:
                best_iou = sc
                best_lab = lab

        if best_lab is None:
            break

        current = np.logical_or(current > 0, label_map == best_lab).astype(np.uint8)
        selected.append(best_lab)
        remaining.remove(best_lab)
        current_iou = best_iou

    return GreedyResult(mask=current.astype(np.uint8), selected_labels=selected, iou=float(current_iou))


def robust_greedy_with_inversion(label_map: np.ndarray, gt_mask: np.ndarray) -> dict[str, Any]:
    gt = gt_mask.astype(np.uint8)
    inv = (1 - gt).astype(np.uint8)

    a = greedy_aggregate_labels(label_map, gt)
    b = greedy_aggregate_labels(label_map, inv)

    if b.iou > a.iou:
        best = b
        used_inv = 1
    else:
        best = a
        used_inv = 0

    return {
        "mask": best.mask,
        "selected_labels": best.selected_labels,
        "iou": float(a.iou),
        "iou_inv": float(b.iou),
        "iou_inv_robust": float(best.iou),
        "used_inversion": int(used_inv),
    }


def default_binary_from_labels(label_map: np.ndarray) -> np.ndarray:
    """Training-free default binary from labels when GT is unavailable.

    Heuristic: choose label maximizing interior-ness and moderate area.
    """
    h, w = label_map.shape
    labels = [int(x) for x in np.unique(label_map).tolist() if int(x) > 0]
    if not labels:
        return np.zeros((h, w), dtype=np.uint8)

    border = np.zeros((h, w), dtype=np.uint8)
    border[0, :] = 1
    border[-1, :] = 1
    border[:, 0] = 1
    border[:, -1] = 1

    total = float(h * w)
    best_lab = labels[0]
    best_score = -1e9

    for lab in labels:
        m = label_map == lab
        area = float(m.sum())
        if area <= 0:
            continue
        area_ratio = area / total
        border_contact = float(np.logical_and(m, border > 0).sum()) / area

        score = (1.0 - border_contact) - 0.30 * area_ratio - max(0.0, area_ratio - 0.85) * 2.0
        if score > best_score:
            best_score = score
            best_lab = lab

    return (label_map == best_lab).astype(np.uint8)


def binary_from_ranked_labels(
    label_map: np.ndarray,
    target_area_ratio: float = 0.60,
    label_order: list[int] | None = None,
    max_labels: int | None = None,
) -> np.ndarray:
    """Build a binary mask by unioning ranked labels until a target area is reached.

    Intended for OpenWorldSAM prompt-conditioned label maps where label ids
    follow prompt-rank order (1=highest-ranked prompt, 2=next, ...).
    This typically yields a coherent foreground partition compared to selecting
    a single label.
    """
    h, w = label_map.shape
    total = float(h * w)
    target = float(max(0.05, min(0.95, target_area_ratio)))

    labels_present = [int(x) for x in np.unique(label_map).tolist() if int(x) > 0]
    if not labels_present:
        return np.zeros((h, w), dtype=np.uint8)

    if label_order is None:
        order = sorted(labels_present)
    else:
        seen = set()
        order = []
        for x in label_order:
            xi = int(x)
            if xi > 0 and xi in labels_present and xi not in seen:
                order.append(xi)
                seen.add(xi)
        for x in sorted(labels_present):
            if x not in seen:
                order.append(x)

    selected: list[int] = []
    area = 0.0
    for lab in order:
        a = float((label_map == lab).sum())
        if a <= 0:
            continue
        selected.append(lab)
        area += a
        if max_labels is not None and len(selected) >= int(max_labels):
            break
        if (area / total) >= target:
            break

    if not selected:
        return default_binary_from_labels(label_map)

    return np.isin(label_map, np.array(selected, dtype=np.int32)).astype(np.uint8)
