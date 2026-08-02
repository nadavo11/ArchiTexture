from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from texturesam_v2.consolidator import ConsolidationConfig
from texturesam_v2.merge import MergeConfig
from texturesam_v2.pipeline import EvalConfig, TextureSAMV2Pipeline
from texturesam_v2.ptd_encoder import PTDTrainConfig, train_ptd_encoder
from texturesam_v2.ptd_v3 import PTDV3TrainConfig, train_ptd_v3_models
from texturesam_v2.ptd_v6_coverage import PTDV6CoverageTrainConfig, train_ptd_v6_coverage_models


FIXED_MERGE = MergeConfig(
    adjacency_dilation=3,
    merge_threshold=0.50,
    w_texture=0.65,
    w_boundary=0.30,
    w_hetero=0.20,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "TextureSAM-v2 strict PTD-v6 coverage protocol: PTD-only external training, "
            "no RWTD-label training/tuning, one-shot RWTD evaluation."
        )
    )
    p.add_argument("--rwtd-root", type=Path, required=True)
    p.add_argument("--prompt-masks-root", type=Path, required=True)
    p.add_argument("--baseline-masks-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--max-images", type=int, default=None)

    p.add_argument("--ptd-root", type=Path, default=Path("<HOME>"))
    p.add_argument("--ptd-encoder-ckpt", type=Path, default=Path("<HOME>"))
    p.add_argument("--ptd-v3-bundle", type=Path, default=Path("<HOME>"))
    p.add_argument(
        "--ptd-v3-metrics-json",
        type=Path,
        default=Path("<HOME>"),
    )
    p.add_argument("--ptd-v6-bundle", type=Path, default=Path("<HOME>"))
    p.add_argument(
        "--ptd-v6-metrics-json",
        type=Path,
        default=Path("<HOME>"),
    )
    p.add_argument("--train-if-missing", action="store_true")

    p.add_argument("--ptd-epochs", type=int, default=2)
    p.add_argument("--ptd-batch-size", type=int, default=48)
    p.add_argument("--ptd-image-size", type=int, default=192)
    p.add_argument("--ptd-max-train-images", type=int, default=120000)
    p.add_argument("--synthetic-samples-v3", type=int, default=2200)
    p.add_argument("--synthetic-samples-v6", type=int, default=1800)
    p.add_argument("--synthetic-image-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=1337)

    p.add_argument(
        "--reference-summary",
        type=Path,
        default=Path("<HOME>"),
    )
    p.add_argument("--reference-name", type=str, default="strict_ptd_v4_fallbackfix")
    return p.parse_args()


def _cfg_ptd_v6(ptd_ckpt: Path, v6_bundle: Path) -> ConsolidationConfig:
    return ConsolidationConfig(
        min_area=32,
        close_kernel=5,
        keep_largest_component=False,
        hole_area_threshold=64,
        descriptor_mode="hybrid_ptd",
        ptd_checkpoint=ptd_ckpt,
        ptd_device="cuda",
        learned_bundle=v6_bundle,
        merge=FIXED_MERGE,
        objective_lambda=0.45,
        objective_mu=0.30,
    )


def maybe_train_ptd_encoder(args: argparse.Namespace) -> dict[str, float | int] | None:
    if args.ptd_encoder_ckpt.exists():
        return None
    if not args.train_if_missing:
        raise FileNotFoundError(
            f"Missing PTD encoder checkpoint: {args.ptd_encoder_ckpt}. "
            "Pass --train-if-missing to train it."
        )
    print("[strict_ptd_v6_cov] Training PTD encoder...")
    m = train_ptd_encoder(
        PTDTrainConfig(
            data_root=args.ptd_root,
            out_ckpt=args.ptd_encoder_ckpt,
            epochs=args.ptd_epochs,
            batch_size=args.ptd_batch_size,
            image_size=args.ptd_image_size,
            max_train_images=args.ptd_max_train_images,
            seed=args.seed,
        )
    )
    print("[strict_ptd_v6_cov] PTD encoder metrics:", json.dumps(m, indent=2, sort_keys=True))
    return m


def maybe_train_v3(args: argparse.Namespace) -> dict[str, float | int] | None:
    if args.ptd_v3_bundle.exists() and args.ptd_v3_metrics_json.exists():
        return None
    if not args.train_if_missing:
        raise FileNotFoundError(
            f"Missing PTD-v3 bundle/metrics: {args.ptd_v3_bundle}, {args.ptd_v3_metrics_json}. "
            "Pass --train-if-missing to train them."
        )
    print("[strict_ptd_v6_cov] Training PTD-v3 graph bundle...")
    m = train_ptd_v3_models(
        PTDV3TrainConfig(
            ptd_root=args.ptd_root,
            ptd_encoder_ckpt=args.ptd_encoder_ckpt,
            out_bundle=args.ptd_v3_bundle,
            out_metrics_json=args.ptd_v3_metrics_json,
            num_samples=args.synthetic_samples_v3,
            image_size=args.synthetic_image_size,
            random_seed=args.seed,
        )
    )
    print("[strict_ptd_v6_cov] PTD-v3 graph metrics:", json.dumps(m, indent=2, sort_keys=True))
    return m


def maybe_train_v6(args: argparse.Namespace) -> dict[str, float | int] | None:
    if args.ptd_v6_bundle.exists() and args.ptd_v6_metrics_json.exists():
        return None
    if not args.train_if_missing:
        raise FileNotFoundError(
            f"Missing PTD-v6 bundle/metrics: {args.ptd_v6_bundle}, {args.ptd_v6_metrics_json}. "
            "Pass --train-if-missing to train them."
        )
    print("[strict_ptd_v6_cov] Training PTD-v6 coverage bundle...")
    m = train_ptd_v6_coverage_models(
        PTDV6CoverageTrainConfig(
            ptd_root=args.ptd_root,
            ptd_encoder_ckpt=args.ptd_encoder_ckpt,
            ptd_v3_bundle=args.ptd_v3_bundle,
            out_bundle=args.ptd_v6_bundle,
            out_metrics_json=args.ptd_v6_metrics_json,
            num_samples=args.synthetic_samples_v6,
            image_size=args.synthetic_image_size,
            random_seed=args.seed,
        )
    )
    print("[strict_ptd_v6_cov] PTD-v6 coverage metrics:", json.dumps(m, indent=2, sort_keys=True))
    return m


def run_v6(args: argparse.Namespace) -> dict[str, float | int | str]:
    out_v6 = args.out_root / "strict_ptd_v6_coverage"
    pipe = TextureSAMV2Pipeline(_cfg_ptd_v6(args.ptd_encoder_ckpt, args.ptd_v6_bundle))
    return pipe.run(
        EvalConfig(
            rwtd_root=args.rwtd_root,
            prompt_masks_root=args.prompt_masks_root,
            baseline_masks_root=args.baseline_masks_root,
            out_dir=out_v6,
            max_images=args.max_images,
        )
    )


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)

    enc_metrics = maybe_train_ptd_encoder(args)
    v3_metrics = maybe_train_v3(args)
    v6_metrics = maybe_train_v6(args)

    print("[strict_ptd_v6_cov] Running strict PTD-v6 coverage on RWTD...")
    v6_sum = run_v6(args)

    report: dict[str, object] = {
        "dataset": "rwtd_kaust256",
        "num_images": int(v6_sum["num_images"]),
        "proposal_source": str(args.prompt_masks_root),
        "protocol": {
            "name": "strict_ptd_v6_coverage",
            "uses_rwtd_labels_for_training": False,
            "uses_rwtd_labels_for_hyperparameter_search": False,
            "uses_rwtd_labels_for_final_metric_reporting": True,
            "frozen_after_ptd_validation_only": True,
            "external_training_data": {
                "texture_encoder": "PTD only",
                "merge_model": "PTD-derived synthetic masks only (v3)",
                "selector_model": "PTD-derived synthetic masks only (v6 coverage-aware)",
            },
        },
        "strict_ptd_v6_coverage": {
            "miou": float(v6_sum["v2_miou"]),
            "ari": float(v6_sum["v2_ari"]),
            "mean_merged_components": float(v6_sum["mean_merged_components"]),
        },
        "baseline_proxy_v5": {
            "miou": float(v6_sum.get("baseline_miou", 0.0)),
            "ari": float(v6_sum.get("baseline_ari", 0.0)),
        },
        "training": {
            "ptd_encoder_ckpt": str(args.ptd_encoder_ckpt),
            "ptd_encoder_metrics": enc_metrics,
            "ptd_v3_bundle": str(args.ptd_v3_bundle),
            "ptd_v3_metrics": v3_metrics,
            "ptd_v6_bundle": str(args.ptd_v6_bundle),
            "ptd_v6_metrics": v6_metrics,
            "ptd_v6_metrics_json": str(args.ptd_v6_metrics_json),
        },
        "artifacts": {
            "strict_ptd_v6_coverage_summary": str(args.out_root / "strict_ptd_v6_coverage" / "summary.json"),
            "strict_ptd_v6_coverage_per_image": str(args.out_root / "strict_ptd_v6_coverage" / "per_image.csv"),
            "strict_ptd_v6_coverage_masks_dir": str(args.out_root / "strict_ptd_v6_coverage" / "masks"),
        },
    }

    if args.reference_summary.exists():
        ref = json.loads(args.reference_summary.read_text(encoding="utf-8"))
        ref_miou = float(ref.get("v2_miou", ref.get("miou", 0.0)))
        ref_ari = float(ref.get("v2_ari", ref.get("ari", 0.0)))
        report["reference"] = {
            "name": args.reference_name,
            "path": str(args.reference_summary),
            "miou": ref_miou,
            "ari": ref_ari,
            "delta_miou_v6_vs_reference": float(v6_sum["v2_miou"]) - ref_miou,
            "delta_ari_v6_vs_reference": float(v6_sum["v2_ari"]) - ref_ari,
        }

    out_json = args.out_root / "strict_summary_ptd_v6_coverage.json"
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
