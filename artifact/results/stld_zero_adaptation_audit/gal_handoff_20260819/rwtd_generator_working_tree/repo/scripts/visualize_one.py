#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from texow_sam.utils.io import load_yaml, read_image_rgb


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize one RWTD prediction bundle")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--run_id", type=str, required=True)
    p.add_argument("--image_id", type=str, required=True)
    p.add_argument("--save_path", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    rwtd_root = Path(cfg["paths"]["rwtd_root"]).expanduser()
    run_root = Path(cfg["paths"]["out_dir"]).expanduser() / "rwtd_runs" / args.run_id

    # Locate source image by trying known extensions.
    img = None
    for ext in cfg["rwtd"]["image_exts"]:
        p = rwtd_root / cfg["rwtd"]["images_dir"] / f"{args.image_id}{ext}"
        if p.exists():
            img = read_image_rgb(p)
            break
    if img is None:
        raise FileNotFoundError(f"Could not locate source image for image_id={args.image_id}")

    panels = {
        "RGB": img,
        "Edges Overlay": read_image_rgb(run_root / "visuals" / f"{args.image_id}_edges_overlay.png"),
        "Labels Color": read_image_rgb(run_root / "visuals" / f"{args.image_id}_labels_color.png"),
        "Binary Overlay": read_image_rgb(run_root / "visuals" / f"{args.image_id}_binary_overlay.png"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (title, arr) in zip(axes.ravel(), panels.items()):
        ax.imshow(arr)
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()

    if args.save_path is None:
        save_path = run_root / "visuals" / f"{args.image_id}_summary4.png"
    else:
        save_path = args.save_path
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
