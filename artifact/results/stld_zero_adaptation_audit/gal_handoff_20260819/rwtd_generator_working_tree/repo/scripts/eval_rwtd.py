#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import adjusted_rand_score

from texow_sam.datasets.rwtd import RWTDDataset
from texow_sam.post.aggregate_to_binary import robust_greedy_with_inversion
from texow_sam.utils.io import (
    ensure_dir,
    load_yaml,
    read_label_npy,
    read_mask_binary,
    save_json,
    write_csv,
    write_mask_binary,
)
from texow_sam.utils.logging import setup_logger
from texow_sam.utils.metrics import boundary_f1, dice_binary, iou_with_inversion, summarize


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate RWTD predictions with robust inversion and greedy aggregation")
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--run_id", type=str, required=True)
    p.add_argument("--rwtd_root", type=Path, default=None)
    p.add_argument("--compare_run_ids", nargs="*", default=[])
    p.add_argument("--csv_name", type=str, default="rwtd_metrics.csv")
    p.add_argument(
        "--boundary_tolerance_px",
        type=int,
        default=2,
        help="Pixel tolerance for boundary F1 matching",
    )
    return p.parse_args()


def evaluate_run(
    cfg: dict,
    run_id: str,
    rwtd_root: Path,
    csv_name: str,
    boundary_tolerance_px: int,
    logger,
) -> dict[str, Any]:
    ds = RWTDDataset(
        root=rwtd_root,
        images_dir=str(cfg["rwtd"]["images_dir"]),
        masks_dir=str(cfg["rwtd"]["masks_dir"]),
        image_exts=cfg["rwtd"]["image_exts"],
        require_masks=True,
    )

    run_root = Path(cfg["paths"]["out_dir"]).expanduser() / "rwtd_runs" / run_id
    masks_dir = run_root / "masks"
    labels_dir = run_root / "labels_npy"
    agg_dir = ensure_dir(run_root / "aggregated_masks")

    if not masks_dir.exists():
        raise FileNotFoundError(f"Run masks folder not found: {masks_dir}")

    rows: list[dict[str, Any]] = []

    for item in ds:
        gt = read_mask_binary(item.mask_path)
        pred_path = masks_dir / f"{item.image_id}.png"
        if not pred_path.exists():
            rows.append({"image_id": item.image_id, "error": f"missing_pred_mask:{pred_path}"})
            continue

        pred = read_mask_binary(pred_path)
        if pred.shape != gt.shape:
            rows.append(
                {
                    "image_id": item.image_id,
                    "error": f"shape_mismatch:pred={pred.shape},gt={gt.shape}",
                }
            )
            continue

        i0, i1, ir, used = iou_with_inversion(pred, gt)
        d0 = dice_binary(pred, gt)
        d1 = dice_binary(pred, 1 - gt)
        dr = d1 if used else d0
        bf_p, bf_r, bf_f1 = boundary_f1(pred, gt, tolerance_px=int(boundary_tolerance_px))
        ari = float(adjusted_rand_score(gt.ravel(), pred.ravel()))

        row: dict[str, Any] = {
            "image_id": item.image_id,
            "iou": float(i0),
            "iou_inv": float(i1),
            "iou_inv_robust": float(ir),
            "used_inversion": int(used),
            "dice": float(d0),
            "dice_inv": float(d1),
            "dice_inv_robust": float(dr),
            "boundary_precision": float(bf_p),
            "boundary_recall": float(bf_r),
            "boundary_f1": float(bf_f1),
            "ari": float(ari),
            "pred_fg_ratio": float(pred.mean()),
            "gt_fg_ratio": float(gt.mean()),
        }

        lbl_path = labels_dir / f"{item.image_id}.npy"
        if bool(cfg["eval"].get("aggregation_greedy", True)) and lbl_path.exists():
            labels = read_label_npy(lbl_path)
            if labels.shape == gt.shape:
                agg = robust_greedy_with_inversion(labels, gt)
                row.update(
                    {
                        # NOTE: oracle aggregation uses GT to pick segments; this is an upper bound.
                        "oracle_agg_iou": float(agg["iou"]),
                        "oracle_agg_iou_inv": float(agg["iou_inv"]),
                        "oracle_agg_iou_inv_robust": float(agg["iou_inv_robust"]),
                        "oracle_agg_used_inversion": int(agg["used_inversion"]),
                        "oracle_agg_num_segments": int(len(agg["selected_labels"])),
                        # Backward-compatible aliases:
                        "agg_iou": float(agg["iou"]),
                        "agg_iou_inv": float(agg["iou_inv"]),
                        "agg_iou_inv_robust": float(agg["iou_inv_robust"]),
                        "agg_used_inversion": int(agg["used_inversion"]),
                        "agg_num_segments": int(len(agg["selected_labels"])),
                    }
                )
                write_mask_binary(agg_dir / f"{item.image_id}.png", agg["mask"])

        rows.append(row)

    ok = [r for r in rows if "error" not in r]
    s_mask = summarize(ok, robust_key="iou_inv_robust").to_dict() if ok else {}

    agg_vals = [float(r["oracle_agg_iou_inv_robust"]) for r in ok if "oracle_agg_iou_inv_robust" in r]
    if agg_vals:
        arr = np.array(agg_vals, dtype=np.float64)
        s_mask.update(
            {
                "num_images_with_oracle_agg": int(len(arr)),
                "mean_oracle_agg_iou_inv_robust": float(arr.mean()),
                "median_oracle_agg_iou_inv_robust": float(np.median(arr)),
                "std_oracle_agg_iou_inv_robust": float(arr.std()),
                # Backward-compatible aliases:
                "num_images_with_agg": int(len(arr)),
                "mean_agg_iou_inv_robust": float(arr.mean()),
                "median_agg_iou_inv_robust": float(np.median(arr)),
                "std_agg_iou_inv_robust": float(arr.std()),
            }
        )

    csv_path = run_root / csv_name
    if bool(cfg["eval"].get("save_csv", True)):
        write_csv(csv_path, rows)

    summary = {
        "run_id": run_id,
        "rwtd_root": str(rwtd_root),
        "run_root": str(run_root),
        "num_rows": len(rows),
        **s_mask,
    }
    save_json(run_root / "eval_summary.json", summary)

    logger.info("[%s] mean robust IoU (pred mask): %.4f", run_id, float(summary.get("mean_robust_iou", 0.0)))
    logger.info("[%s] mean robust Dice (pred mask): %.4f", run_id, float(summary.get("mean_robust_dice", 0.0)))
    logger.info("[%s] mean boundary F1@%dpx: %.4f", run_id, int(boundary_tolerance_px), float(summary.get("mean_boundary_f1", 0.0)))
    if "mean_oracle_agg_iou_inv_robust" in summary:
        logger.info(
            "[%s] mean robust IoU (oracle aggregation upper-bound): %.4f",
            run_id,
            float(summary["mean_oracle_agg_iou_inv_robust"]),
        )

    return summary


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    rwtd_root = args.rwtd_root if args.rwtd_root is not None else Path(cfg["paths"]["rwtd_root"]).expanduser()
    logger = setup_logger("eval_rwtd", Path(cfg["paths"]["out_dir"]).expanduser() / "rwtd_runs" / f"eval_{args.run_id}.log")

    run_ids = [args.run_id] + list(args.compare_run_ids)
    summaries = []
    for rid in run_ids:
        summaries.append(
            evaluate_run(
                cfg=cfg,
                run_id=rid,
                rwtd_root=rwtd_root,
                csv_name=args.csv_name,
                boundary_tolerance_px=int(args.boundary_tolerance_px),
                logger=logger,
            )
        )

    if len(summaries) > 1:
        logger.info("Comparison summary:")
        for s in summaries:
            logger.info(
                "run=%s mean_robust_iou=%.4f mean_oracle_agg_robust_iou=%s",
                s["run_id"],
                float(s.get("mean_robust_iou", 0.0)),
                f"{float(s['mean_oracle_agg_iou_inv_robust']):.4f}" if "mean_oracle_agg_iou_inv_robust" in s else "n/a",
            )


if __name__ == "__main__":
    main()
