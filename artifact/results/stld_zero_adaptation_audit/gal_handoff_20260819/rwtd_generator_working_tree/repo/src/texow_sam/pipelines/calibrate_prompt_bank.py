from __future__ import annotations

from pathlib import Path

from texow_sam.datasets.dtd import DTDDataset
from texow_sam.datasets.ptd import PTDDataset
from texow_sam.models.openworldsam_wrapper import OpenWorldSAMWrapper
from texow_sam.prompts.calibration import calibrate_prompt_bank
from texow_sam.utils.io import ensure_dir


def run_calibration(cfg: dict, logger) -> dict:
    paths = cfg["paths"]
    ow_cfg = cfg["openworldsam"]

    dtd_root = Path(paths["dtd_root"]).expanduser() if paths.get("dtd_root") else Path("")
    ptd_root = Path(paths["ptd_root"]).expanduser() if paths.get("ptd_root") else Path("")
    cache_dir = Path(paths["cache_dir"]).expanduser()
    out_dir = Path(paths["out_dir"]).expanduser()

    dtd = DTDDataset(dtd_root) if str(dtd_root) else DTDDataset(Path("/nonexistent"))
    ptd = PTDDataset(ptd_root) if str(ptd_root) else PTDDataset(Path("/nonexistent"))

    logger.info("DTD images indexed: %d", len(dtd.items))
    logger.info("PTD images indexed: %d", len(ptd.items))

    if len(dtd.items) == 0 and len(ptd.items) == 0:
        raise RuntimeError(
            "No DTD/PTD images found for calibration. "
            "Set paths.dtd_root and/or paths.ptd_root in config."
        )

    ow = OpenWorldSAMWrapper(
        repo_path=Path(ow_cfg["repo_submodule_or_path"]).expanduser() if ow_cfg.get("repo_submodule_or_path") else None,
        cache_dir=ensure_dir(cache_dir / "openworldsam"),
        device=str(ow_cfg.get("device", "cuda")),
        precision=str(ow_cfg.get("precision", "fp16")),
        batch_size=int(ow_cfg.get("batch_size", 1)),
        infer_cmd_template=str(ow_cfg.get("infer_cmd_template", "")),
        command_timeout_sec=int(ow_cfg.get("command_timeout_sec", 180)),
        demo_config_file=str(ow_cfg.get("demo_config_file", "")),
        weights_path=str(ow_cfg.get("weights_path", "")),
    )
    logger.info("OpenWorldSAM backend: %s (%s)", ow.backend, ow.init_message)

    report_dir = ensure_dir(out_dir / "calibration_reports")
    calibration_cache = ensure_dir(cache_dir / "calibration")

    result = calibrate_prompt_bank(
        cfg=cfg,
        ow=ow,
        dtd=dtd,
        ptd=ptd,
        out_report_dir=report_dir,
        out_cache_dir=calibration_cache,
        logger=logger,
    )
    return result
