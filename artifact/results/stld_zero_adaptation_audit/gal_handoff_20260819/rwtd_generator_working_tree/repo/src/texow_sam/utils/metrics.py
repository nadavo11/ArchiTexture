from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt


EPS = 1e-8


def iou_binary(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.astype(bool)
    bb = b.astype(bool)
    inter = float(np.logical_and(aa, bb).sum())
    union = float(np.logical_or(aa, bb).sum())
    return inter / (union + EPS)


def dice_binary(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.astype(bool)
    bb = b.astype(bool)
    inter = float(np.logical_and(aa, bb).sum())
    denom = float(aa.sum() + bb.sum())
    return (2.0 * inter) / (denom + EPS)


def boundary_map_4n(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    e = np.zeros_like(m, dtype=bool)
    e[:, 1:] |= m[:, 1:] != m[:, :-1]
    e[1:, :] |= m[1:, :] != m[:-1, :]
    return e


def boundary_f1(pred_mask: np.ndarray, gt_mask: np.ndarray, tolerance_px: int = 2) -> tuple[float, float, float]:
    bp = boundary_map_4n(pred_mask)
    bg = boundary_map_4n(gt_mask)

    if bp.sum() == 0 and bg.sum() == 0:
        return 1.0, 1.0, 1.0
    if bp.sum() == 0 or bg.sum() == 0:
        return 0.0, 0.0, 0.0

    dt_bg = distance_transform_edt(~bg)
    dt_bp = distance_transform_edt(~bp)

    matched_pred = float((dt_bg[bp] <= float(tolerance_px)).sum())
    matched_gt = float((dt_bp[bg] <= float(tolerance_px)).sum())

    precision = matched_pred / (float(bp.sum()) + EPS)
    recall = matched_gt / (float(bg.sum()) + EPS)
    f1 = (2.0 * precision * recall) / (precision + recall + EPS)
    return precision, recall, f1


def iou_with_inversion(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float, int]:
    i0 = iou_binary(pred, gt)
    i1 = iou_binary(pred, 1 - gt)
    if i1 > i0:
        return i0, i1, i1, 1
    return i0, i1, i0, 0


@dataclass
class Summary:
    num_images: int
    mean_iou: float
    mean_robust_iou: float
    median_robust_iou: float
    std_robust_iou: float
    mean_dice: float = 0.0
    mean_robust_dice: float = 0.0
    median_robust_dice: float = 0.0
    std_robust_dice: float = 0.0
    mean_boundary_f1: float = 0.0
    median_boundary_f1: float = 0.0
    std_boundary_f1: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_images": self.num_images,
            "mean_iou": self.mean_iou,
            "mean_robust_iou": self.mean_robust_iou,
            "median_robust_iou": self.median_robust_iou,
            "std_robust_iou": self.std_robust_iou,
            "mean_dice": self.mean_dice,
            "mean_robust_dice": self.mean_robust_dice,
            "median_robust_dice": self.median_robust_dice,
            "std_robust_dice": self.std_robust_dice,
            "mean_boundary_f1": self.mean_boundary_f1,
            "median_boundary_f1": self.median_boundary_f1,
            "std_boundary_f1": self.std_boundary_f1,
        }


def summarize(rows: list[dict[str, Any]], robust_key: str = "iou_inv_robust") -> Summary:
    if not rows:
        return Summary(0, 0.0, 0.0, 0.0, 0.0)
    iou = np.array([float(r["iou"]) for r in rows], dtype=np.float64)
    rob = np.array([float(r[robust_key]) for r in rows], dtype=np.float64)
    dice = np.array([float(r.get("dice", 0.0)) for r in rows], dtype=np.float64)
    dice_rob = np.array([float(r.get("dice_inv_robust", 0.0)) for r in rows], dtype=np.float64)
    bf1 = np.array([float(r.get("boundary_f1", 0.0)) for r in rows], dtype=np.float64)
    return Summary(
        num_images=len(rows),
        mean_iou=float(iou.mean()),
        mean_robust_iou=float(rob.mean()),
        median_robust_iou=float(np.median(rob)),
        std_robust_iou=float(rob.std()),
        mean_dice=float(dice.mean()) if len(dice) else 0.0,
        mean_robust_dice=float(dice_rob.mean()) if len(dice_rob) else 0.0,
        median_robust_dice=float(np.median(dice_rob)) if len(dice_rob) else 0.0,
        std_robust_dice=float(dice_rob.std()) if len(dice_rob) else 0.0,
        mean_boundary_f1=float(bf1.mean()) if len(bf1) else 0.0,
        median_boundary_f1=float(np.median(bf1)) if len(bf1) else 0.0,
        std_boundary_f1=float(bf1.std()) if len(bf1) else 0.0,
    )
