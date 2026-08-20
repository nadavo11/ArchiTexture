from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

from texow_sam.models.openworldsam_wrapper import OWMaskPrediction


def _fill_unassigned_nearest(label_map: np.ndarray) -> np.ndarray:
    out = label_map.copy()
    bg = out == 0
    if not np.any(bg):
        return out
    if not np.any(~bg):
        return out

    _, inds = distance_transform_edt(bg, return_indices=True)
    rr, cc = inds
    out[bg] = out[rr[bg], cc[bg]]
    return out


def merge_prompt_masks(
    prompt_entries: list[dict[str, Any]],
    prompt_predictions: dict[str, list[OWMaskPrediction]],
    image_hw: tuple[int, int],
    allow_overlap: bool = True,
    overlap_resolution: str = "max_confidence",
    fill_unassigned: str = "nearest",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Merge per-prompt masks into one label map.

    Label convention:
    - 0: background/unassigned (may later be filled)
    - 1..N: selected prompt IDs in the order of prompt_entries
    """
    h, w = image_hw
    label_map = np.zeros((h, w), dtype=np.int32)
    conf_map = np.zeros((h, w), dtype=np.float32)

    prompt_stats: list[dict[str, Any]] = []
    overlap_pixels = 0

    for label_id, entry in enumerate(prompt_entries, start=1):
        prompt = str(entry["prompt"])
        preds = prompt_predictions.get(prompt, [])

        area_union = np.zeros((h, w), dtype=np.uint8)
        local_overlap = 0
        used_masks = 0

        for pred in preds:
            m = (pred.mask > 0)
            if not np.any(m):
                continue
            used_masks += 1

            if allow_overlap and overlap_resolution == "max_confidence":
                assign = np.logical_and(m, pred.score >= conf_map)
                local_overlap += int(np.logical_and(m, label_map > 0).sum())
                label_map[assign] = label_id
                conf_map[assign] = float(pred.score)
            else:
                # non-overlap strict: assign only where empty
                assign = np.logical_and(m, label_map == 0)
                label_map[assign] = label_id
                conf_map[assign] = float(pred.score)

            area_union = np.logical_or(area_union > 0, m).astype(np.uint8)

        overlap_pixels += local_overlap
        prompt_stats.append(
            {
                "label_id": label_id,
                "word": entry.get("word", ""),
                "prompt": prompt,
                "num_masks_used": used_masks,
                "mask_area": int(area_union.sum()),
                "calibration_score": float(entry.get("combined_score", 0.0)),
            }
        )

    pre_fill_unassigned = int((label_map == 0).sum())
    if fill_unassigned == "nearest":
        label_map = _fill_unassigned_nearest(label_map)
    post_fill_unassigned = int((label_map == 0).sum())

    report = {
        "num_prompts": len(prompt_entries),
        "num_labels_nonzero": int(len(np.unique(label_map[label_map > 0]))),
        "overlap_pixels": int(overlap_pixels),
        "unassigned_before_fill": pre_fill_unassigned,
        "unassigned_after_fill": post_fill_unassigned,
        "fill_mode": fill_unassigned,
        "prompt_stats": prompt_stats,
    }
    return label_map, report
