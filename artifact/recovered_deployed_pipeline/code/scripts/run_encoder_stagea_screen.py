#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from texturesam_v2.consolidator import ConsolidationConfig
from texturesam_v2.merge import MergeConfig
from texturesam_v2.pipeline import EvalConfig, TextureSAMV2Pipeline
from texturesam_v2.ptd_encoder import PTDTrainConfig, train_ptd_encoder
from texturesam_v2.ptd_learned import PTDLearnedTrainConfig, train_ptd_learned_models


FIXED_MERGE = MergeConfig(
    adjacency_dilation=3,
    merge_threshold=0.50,
    w_texture=0.65,
    w_boundary=0.30,
    w_hetero=0.20,
)


@dataclass(frozen=True)
class VariantSpec:
    name: str
    backbone: str
    pretrained: bool
    image_size: int
    emb_dim: int
    use_ring: bool
    ring_dilation: int
    ring_min_pixels: int = 24
    supcon_weight: float = 0.10
    supcon_temperature: float = 0.07


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Stage-A encoder screening for ArchiTexture. Trains candidate PTD encoders, "
            "re-trains PTD learned bundles with each descriptor, and evaluates on RWTD."
        )
    )
    p.add_argument("--rwtd-root", type=Path, required=True)
    p.add_argument("--prompt-masks-root", type=Path, required=True)
    p.add_argument("--baseline-masks-root", type=Path, required=True)
    p.add_argument("--ptd-root", type=Path, default=Path("<HOME>"))
    p.add_argument("--artifacts-root", type=Path, default=Path("<HOME>"))
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--max-images", type=int, default=64)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--ptd-epochs", type=int, default=6)
    p.add_argument("--ptd-batch-size", type=int, default=48)
    p.add_argument("--ptd-max-train-images", type=int, default=80000)
    p.add_argument("--ptd-max-val-images", type=int, default=20000)
    p.add_argument("--synthetic-samples", type=int, default=320)
    p.add_argument("--synthetic-image-size", type=int, default=256)
    p.add_argument("--train-if-missing", action="store_true")
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument(
        "--variants",
        type=str,
        default="tiny_pre_ring,small_pre_ring,base_pre_ring",
        help=(
            "Comma-separated variant keys. Choices: tiny_pre_ring, small_pre_ring, "
            "small_pre_ring_hi, base_pre_ring, vitb16_pre_ring, swinb_pre_ring, tiny_scratch_region"
        ),
    )
    return p.parse_args()


def variant_table() -> dict[str, VariantSpec]:
    return {
        "tiny_pre_ring": VariantSpec(
            name="tiny_pre_ring",
            backbone="convnext_tiny",
            pretrained=True,
            image_size=192,
            emb_dim=384,
            use_ring=True,
            ring_dilation=9,
            supcon_weight=0.10,
        ),
        "small_pre_ring": VariantSpec(
            name="small_pre_ring",
            backbone="convnext_small",
            pretrained=True,
            image_size=192,
            emb_dim=512,
            use_ring=True,
            ring_dilation=9,
            supcon_weight=0.12,
        ),
        "small_pre_ring_hi": VariantSpec(
            name="small_pre_ring_hi",
            backbone="convnext_small",
            pretrained=True,
            image_size=192,
            emb_dim=512,
            use_ring=True,
            ring_dilation=9,
            supcon_weight=0.14,
        ),
        "base_pre_ring": VariantSpec(
            name="base_pre_ring",
            backbone="convnext_base",
            pretrained=True,
            image_size=192,
            emb_dim=512,
            use_ring=True,
            ring_dilation=11,
            supcon_weight=0.12,
        ),
        "tiny_scratch_region": VariantSpec(
            name="tiny_scratch_region",
            backbone="convnext_tiny",
            pretrained=False,
            image_size=192,
            emb_dim=384,
            use_ring=False,
            ring_dilation=9,
            supcon_weight=0.0,
        ),
        "vitb16_pre_ring": VariantSpec(
            name="vitb16_pre_ring",
            backbone="timm:vit_base_patch16_224",
            pretrained=True,
            image_size=224,
            emb_dim=512,
            use_ring=True,
            ring_dilation=9,
            supcon_weight=0.12,
        ),
        "swinb_pre_ring": VariantSpec(
            name="swinb_pre_ring",
            backbone="timm:swin_base_patch4_window7_224",
            pretrained=True,
            image_size=224,
            emb_dim=512,
            use_ring=True,
            ring_dilation=9,
            supcon_weight=0.12,
        ),
    }


def _cfg_variant(ckpt: Path, bundle: Path, spec: VariantSpec, *, device: str) -> ConsolidationConfig:
    return ConsolidationConfig(
        min_area=32,
        close_kernel=5,
        keep_largest_component=True,
        hole_area_threshold=64,
        descriptor_mode="hybrid_ptd",
        ptd_checkpoint=ckpt,
        ptd_device=device,
        ptd_use_ring_context=spec.use_ring,
        ptd_ring_dilation=spec.ring_dilation,
        ptd_ring_min_pixels=spec.ring_min_pixels,
        learned_bundle=bundle,
        merge=FIXED_MERGE,
        objective_lambda=0.45,
        objective_mu=0.30,
    )


def _run_eval(
    *,
    cfg: ConsolidationConfig,
    out_dir: Path,
    rwtd_root: Path,
    prompt_masks_root: Path,
    baseline_masks_root: Path,
    max_images: int | None,
) -> dict[str, float | int | str]:
    pipe = TextureSAMV2Pipeline(cfg)
    return pipe.run(
        EvalConfig(
            rwtd_root=rwtd_root,
            prompt_masks_root=prompt_masks_root,
            baseline_masks_root=baseline_masks_root,
            out_dir=out_dir,
            max_images=max_images,
        )
    )


def _ensure_encoder(args: argparse.Namespace, spec: VariantSpec, ckpt: Path) -> dict[str, float | int] | None:
    if ckpt.exists() and not args.force_retrain:
        return None
    if not args.train_if_missing and not args.force_retrain:
        raise FileNotFoundError(f"Missing encoder checkpoint for {spec.name}: {ckpt}")
    print(f"[stageA] train encoder: {spec.name}")
    return train_ptd_encoder(
        PTDTrainConfig(
            data_root=args.ptd_root,
            out_ckpt=ckpt,
            epochs=args.ptd_epochs,
            batch_size=args.ptd_batch_size,
            image_size=spec.image_size,
            emb_dim=spec.emb_dim,
            backbone=spec.backbone,
            pretrained=spec.pretrained,
            supcon_weight=spec.supcon_weight,
            supcon_temperature=spec.supcon_temperature,
            seed=args.seed,
            device=args.device,
            max_train_images=args.ptd_max_train_images,
            max_val_images=args.ptd_max_val_images,
        )
    )


def _ensure_bundle(
    args: argparse.Namespace,
    spec: VariantSpec,
    ckpt: Path,
    bundle: Path,
    metrics_json: Path,
) -> dict[str, float | int] | None:
    if bundle.exists() and metrics_json.exists() and not args.force_retrain:
        return None
    if not args.train_if_missing and not args.force_retrain:
        raise FileNotFoundError(f"Missing learned bundle for {spec.name}: {bundle}")
    print(f"[stageA] train learned bundle: {spec.name}")
    return train_ptd_learned_models(
        PTDLearnedTrainConfig(
            ptd_root=args.ptd_root,
            ptd_encoder_ckpt=ckpt,
            out_bundle=bundle,
            out_metrics_json=metrics_json,
            num_samples=args.synthetic_samples,
            image_size=args.synthetic_image_size,
            random_seed=args.seed,
        )
    )


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    args.artifacts_root.mkdir(parents=True, exist_ok=True)

    vt = variant_table()
    chosen_keys = [x.strip() for x in args.variants.split(",") if x.strip()]
    chosen: list[VariantSpec] = []
    for k in chosen_keys:
        if k not in vt:
            raise ValueError(f"Unknown variant key: {k}. Available: {', '.join(sorted(vt.keys()))}")
        chosen.append(vt[k])

    rows: list[dict[str, float | int | str]] = []
    for spec in chosen:
        ckpt = args.artifacts_root / f"ptd_encoder_{spec.name}.pt"
        bundle = args.artifacts_root / f"ptd_learned_{spec.name}.pkl"
        bundle_metrics = args.artifacts_root / f"ptd_learned_{spec.name}_metrics.json"
        out_dir = args.out_root / spec.name

        enc_metrics = _ensure_encoder(args, spec, ckpt)
        learned_metrics = _ensure_bundle(args, spec, ckpt, bundle, bundle_metrics)

        summary = _run_eval(
            cfg=_cfg_variant(ckpt, bundle, spec, device=args.device),
            out_dir=out_dir,
            rwtd_root=args.rwtd_root,
            prompt_masks_root=args.prompt_masks_root,
            baseline_masks_root=args.baseline_masks_root,
            max_images=args.max_images,
        )
        row = {
            "variant": spec.name,
            "backbone": spec.backbone,
            "pretrained": int(spec.pretrained),
            "use_ring": int(spec.use_ring),
            "emb_dim": int(spec.emb_dim),
            "v2_miou": float(summary.get("v2_miou", 0.0)),
            "v2_ari": float(summary.get("v2_ari", 0.0)),
            "delta_miou_vs_baseline": float(summary.get("delta_miou_vs_baseline", 0.0)),
            "delta_ari_vs_baseline": float(summary.get("delta_ari_vs_baseline", 0.0)),
            "num_images": int(summary.get("num_images", 0)),
            "encoder_ckpt": str(ckpt),
            "learned_bundle": str(bundle),
            "encoder_metrics_trained_now": int(enc_metrics is not None),
            "learned_metrics_trained_now": int(learned_metrics is not None),
            "summary_json": str(out_dir / "summary.json"),
        }
        rows.append(row)
        print(f"[stageA] {spec.name}: mIoU={row['v2_miou']:.4f} ARI={row['v2_ari']:.4f}")

    rows = sorted(rows, key=lambda r: (float(r["v2_miou"]), float(r["v2_ari"])), reverse=True)
    out_csv = args.out_root / "stageA_ranking.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            w.writeheader()
            w.writerows(rows)

    payload = {
        "stage": "encoder_stageA_screen",
        "max_images": args.max_images,
        "variants": [r["variant"] for r in rows],
        "ranking_csv": str(out_csv),
        "rows": rows,
    }
    out_json = args.out_root / "stageA_summary.json"
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
