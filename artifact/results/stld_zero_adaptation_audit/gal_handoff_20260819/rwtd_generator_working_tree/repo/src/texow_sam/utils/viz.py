from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .io import ensure_dir, write_rgb


def labels_to_color(labels: np.ndarray) -> np.ndarray:
    labels_i = labels.astype(np.int64)
    max_lab = int(labels_i.max()) if labels_i.size else 0
    lut = np.zeros((max_lab + 1, 3), dtype=np.uint8)
    for i in range(max_lab + 1):
        lut[i] = [
            (37 * i + 13) % 256,
            (97 * i + 101) % 256,
            (173 * i + 53) % 256,
        ]
    return lut[labels_i]


def overlay_mask(image_rgb: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.4) -> np.ndarray:
    out = image_rgb.astype(np.float32).copy()
    c = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    m = mask.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * c
    return np.clip(out, 0, 255).astype(np.uint8)


def overlay_edges(image_rgb: np.ndarray, edge_mask: np.ndarray, color: tuple[int, int, int] = (255, 0, 0)) -> np.ndarray:
    out = image_rgb.copy()
    out[edge_mask.astype(bool)] = np.array(color, dtype=np.uint8)
    return out


def save_prompt_masks_montage(path: Path, image_rgb: np.ndarray, prompt_masks: list[tuple[str, np.ndarray]]) -> None:
    ensure_dir(path.parent)
    n = len(prompt_masks)
    cols = 3
    rows = max(1, int(np.ceil(n / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    if rows == 1:
        axes = np.array([axes])

    flat_axes = axes.ravel()
    for i, ax in enumerate(flat_axes):
        if i >= n:
            ax.axis("off")
            continue
        prompt, mask = prompt_masks[i]
        ax.imshow(overlay_mask(image_rgb, mask, color=(255, 120, 0), alpha=0.5))
        ax.set_title(prompt, fontsize=8)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_standard_visuals(
    out_dir: Path,
    stem: str,
    image_rgb: np.ndarray,
    label_map: np.ndarray,
    edge_map: np.ndarray,
    binary_mask: np.ndarray,
) -> None:
    ensure_dir(out_dir)
    label_color = labels_to_color(label_map)
    write_rgb(out_dir / f"{stem}_labels_color.png", label_color)
    write_rgb(out_dir / f"{stem}_labels_overlay.png", overlay_mask(image_rgb, label_map > 0, color=(0, 255, 0), alpha=0.25))
    write_rgb(out_dir / f"{stem}_edges_overlay.png", overlay_edges(image_rgb, edge_map))
    write_rgb(out_dir / f"{stem}_binary_overlay.png", overlay_mask(image_rgb, binary_mask, color=(0, 180, 255), alpha=0.35))
