from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class AugRecord:
    flip_h: bool = False
    flip_v: bool = False
    crop_box: tuple[int, int, int, int] | None = None  # x0,y0,x1,y1 in original coordinates


def apply_flip(image: np.ndarray, flip_h: bool, flip_v: bool) -> tuple[np.ndarray, AugRecord]:
    out = image.copy()
    if flip_h:
        out = out[:, ::-1]
    if flip_v:
        out = out[::-1, :]
    return out, AugRecord(flip_h=flip_h, flip_v=flip_v, crop_box=None)


def invert_flip_mask(mask: np.ndarray, record: AugRecord) -> np.ndarray:
    out = mask.copy()
    if record.flip_v:
        out = out[::-1, :]
    if record.flip_h:
        out = out[:, ::-1]
    return out


def random_crop_resize(
    image: np.ndarray,
    scale_low: float,
    scale_high: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, AugRecord]:
    h, w = image.shape[:2]
    scale = float(rng.uniform(scale_low, scale_high))
    ch = max(8, int(round(h * scale)))
    cw = max(8, int(round(w * scale)))
    ch = min(ch, h)
    cw = min(cw, w)
    y0 = int(rng.integers(0, max(1, h - ch + 1)))
    x0 = int(rng.integers(0, max(1, w - cw + 1)))
    y1 = y0 + ch
    x1 = x0 + cw
    crop = image[y0:y1, x0:x1]
    resized = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    return resized, AugRecord(crop_box=(x0, y0, x1, y1))


def invert_crop_resize_mask(mask_aug: np.ndarray, record: AugRecord, target_hw: tuple[int, int]) -> np.ndarray:
    h, w = target_hw
    if record.crop_box is None:
        return mask_aug
    x0, y0, x1, y1 = record.crop_box
    ch = y1 - y0
    cw = x1 - x0

    crop_mask = cv2.resize(mask_aug.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((h, w), dtype=np.uint8)
    out[y0:y1, x0:x1] = crop_mask
    return out


def apply_color_jitter_small(image: np.ndarray, jitter: tuple[float, float, float, float], rng: np.random.Generator) -> np.ndarray:
    """Small jitter in HSV/brightness; intentionally mild for stability checks."""
    b_j, c_j, s_j, h_j = jitter

    img = image.astype(np.float32) / 255.0

    # brightness and contrast
    b = float(rng.uniform(1.0 - b_j, 1.0 + b_j))
    c = float(rng.uniform(1.0 - c_j, 1.0 + c_j))
    img = (img - 0.5) * c + 0.5
    img = img * b
    img = np.clip(img, 0.0, 1.0)

    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    sat_scale = float(rng.uniform(1.0 - s_j, 1.0 + s_j))
    hue_shift = float(rng.uniform(-h_j, h_j)) * 180.0

    hsv[..., 1] = np.clip(hsv[..., 1] * sat_scale, 0, 255)
    hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180.0

    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return out
