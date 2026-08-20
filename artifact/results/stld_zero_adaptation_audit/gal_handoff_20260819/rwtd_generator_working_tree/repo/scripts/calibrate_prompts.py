#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from texow_sam.pipelines.calibrate_prompt_bank import run_calibration
from texow_sam.utils.io import load_yaml
from texow_sam.utils.logging import log_environment, setup_logger
from texow_sam.utils.seeding import set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline texture prompt-bank calibration on DTD/PTD")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--log_file", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    set_seed(seed=int(cfg["runtime"]["seed"]), deterministic=bool(cfg["runtime"]["deterministic"]))

    out_dir = Path(cfg["paths"]["out_dir"]).expanduser() / "calibration_reports"
    logger = setup_logger("calibrate_prompts", args.log_file or (out_dir / "calibrate_prompts.log"))
    log_environment(logger)

    result = run_calibration(cfg, logger)
    logger.info("Calibration result: %s", result)


if __name__ == "__main__":
    main()
