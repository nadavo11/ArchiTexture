#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from texow_sam.pipelines.ablate_vlm_prompting import run_vlm_ablation
from texow_sam.pipelines.run_rwtd_inference import run_rwtd_inference
from texow_sam.utils.io import load_yaml
from texow_sam.utils.logging import log_environment, setup_logger
from texow_sam.utils.seeding import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run RWTD inference with calibrated OpenWorldSAM texture prompts")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--run_id", type=str, default="ow_calibrated")
    p.add_argument(
        "--mode",
        type=str,
        default="openworldsam",
        choices=["openworldsam", "vlm_freeform", "baseline_multik", "both", "ablate_vlm"],
        help="Inference mode",
    )
    p.add_argument(
        "--prompt_strategy",
        type=str,
        default=None,
        choices=["bank_topk_global", "vlm_guided"],
        help="Prompt strategy for openworldsam mode",
    )
    p.add_argument("--rwtd_root", type=Path, default=None)
    p.add_argument("--log_file", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    if args.rwtd_root is not None:
        cfg["paths"]["rwtd_root"] = str(args.rwtd_root)

    set_seed(seed=int(cfg["runtime"]["seed"]), deterministic=bool(cfg["runtime"]["deterministic"]))

    out_root = Path(cfg["paths"]["out_dir"]).expanduser() / "rwtd_runs"
    logger = setup_logger("run_rwtd", args.log_file or (out_root / f"{args.run_id}.log"))
    log_environment(logger)

    if args.mode == "both":
        s1 = run_rwtd_inference(
            cfg=cfg,
            run_id=f"{args.run_id}_ow",
            prompt_strategy=args.prompt_strategy,
            mode="openworldsam",
            logger=logger,
        )
        s2 = run_rwtd_inference(
            cfg=cfg,
            run_id=f"{args.run_id}_baseline",
            prompt_strategy="bank_topk_global",
            mode="baseline_multik",
            logger=logger,
        )
        logger.info("Completed both modes: ow=%s baseline=%s", s1, s2)
        return

    if args.mode == "ablate_vlm":
        out = run_vlm_ablation(cfg=cfg, base_run_id=args.run_id, logger=logger)
        logger.info("Ablation completed: %s", out)
        return

    summary = run_rwtd_inference(
        cfg=cfg,
        run_id=args.run_id,
        prompt_strategy=args.prompt_strategy,
        mode=args.mode,
        logger=logger,
    )
    logger.info("Run completed: %s", summary)


if __name__ == "__main__":
    main()
