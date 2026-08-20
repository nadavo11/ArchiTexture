#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from texow_sam.pipelines.run_rwtd_inference import run_on_folder_inference
from texow_sam.utils.io import list_images, load_yaml
from texow_sam.utils.logging import setup_logger
from texow_sam.utils.seeding import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run OpenWorldSAM/baseline texture pipeline on an arbitrary image folder")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--input_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, default=Path("outputs/folder_run"))
    p.add_argument("--mode", type=str, default="openworldsam", choices=["openworldsam", "baseline_multik"])
    p.add_argument("--prompt_strategy", type=str, default="bank_topk_global", choices=["bank_topk_global", "vlm_guided"])
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    set_seed(seed=int(cfg["runtime"]["seed"]), deterministic=bool(cfg["runtime"]["deterministic"]))

    logger = setup_logger("run_on_folder", args.out_dir / "run_on_folder.log")

    image_paths = list_images(args.input_dir, cfg["rwtd"]["image_exts"])
    if args.limit is not None:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        raise RuntimeError(f"No images found in {args.input_dir}")

    summary = run_on_folder_inference(
        cfg=cfg,
        image_paths=image_paths,
        out_root=args.out_dir,
        prompt_strategy=args.prompt_strategy,
        mode=args.mode,
        logger=logger,
    )
    logger.info("Done: %s", summary)


if __name__ == "__main__":
    main()
