from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {path}")
    return data


def save_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_image_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path: Path, image_rgb: np.ndarray) -> None:
    ensure_dir(path.parent)
    out = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), out)
    if not ok:
        raise IOError(f"Failed to write image: {path}")


def read_mask_binary(path: Path, threshold: int = 127) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Failed to read mask: {path}")
    return (m > threshold).astype(np.uint8)


def write_mask_binary(path: Path, mask: np.ndarray) -> None:
    ensure_dir(path.parent)
    out = (mask.astype(np.uint8) > 0).astype(np.uint8) * 255
    ok = cv2.imwrite(str(path), out)
    if not ok:
        raise IOError(f"Failed to write mask: {path}")


def write_label_png(path: Path, labels: np.ndarray) -> None:
    ensure_dir(path.parent)
    max_lab = int(labels.max()) if labels.size else 0
    if max_lab <= 255:
        out = labels.astype(np.uint8)
    elif max_lab <= 65535:
        out = labels.astype(np.uint16)
    else:
        raise ValueError("Label ids exceed uint16 range; use NPY output instead")
    ok = cv2.imwrite(str(path), out)
    if not ok:
        raise IOError(f"Failed to write label PNG: {path}")


def write_label_npy(path: Path, labels: np.ndarray) -> None:
    ensure_dir(path.parent)
    np.save(path, labels.astype(np.int32))


def read_label_npy(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    arr = np.load(path)
    if arr.ndim != 2:
        raise ValueError(f"Expected HxW label map, got {arr.shape}")
    return arr.astype(np.int32)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def list_images(root: Path, exts: Iterable[str]) -> list[Path]:
    if not root.exists():
        return []
    ext_set = {e.lower() for e in exts}
    out = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in ext_set]
    return sorted(out)


def hash_text(s: str) -> str:
    import hashlib

    return hashlib.sha1(s.encode("utf-8")).hexdigest()
