from __future__ import annotations

from texow_sam.pipelines.run_rwtd_inference import run_rwtd_inference


def run_vlm_ablation(cfg: dict, base_run_id: str, logger) -> dict:
    run_a = f"{base_run_id}_bank_topk"
    run_b = f"{base_run_id}_vlm_guided"

    logger.info("Running ablation A: %s", run_a)
    a = run_rwtd_inference(
        cfg=cfg,
        run_id=run_a,
        prompt_strategy="bank_topk_global",
        mode="openworldsam",
        logger=logger,
    )

    logger.info("Running ablation B: %s", run_b)
    b = run_rwtd_inference(
        cfg=cfg,
        run_id=run_b,
        prompt_strategy="vlm_guided",
        mode="openworldsam",
        logger=logger,
    )

    return {"bank_topk_global": a, "vlm_guided": b}
