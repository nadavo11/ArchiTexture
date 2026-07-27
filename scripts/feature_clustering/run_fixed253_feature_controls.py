"""Fixed-253 feature-control table (Q005/Q009/Q010 closure).

Runs the IDENTICAL feature-probe protocol as ``control_feature_probe.py``
(frozen source -> 64x64 bilinear -> L2-norm -> deterministic cosine k=2 ->
nearest upsample -> permutation-invariant mIoU-then-ARI) but over the official
RWTD-256 population (local raw root ``datasets/RWTD``), restricted to the 253
common IDs used by the proposal-route ``official_export_common253``.

This is deliberately the probe's per-image permutation-invariant evaluator, NOT
the official no-aggregation instance evaluator; the two are not interchangeable.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "scripts/feature_clustering/src"
for _p in (str(SRC), str(ROOT), str(ROOT / "scripts/feature_clustering")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rwtd_sam3.data.rwtd import iter_rwtd_samples  # noqa: E402
from rwtd_sam3.models.sam3_coarse_vs_fine_scale_probe import (  # noqa: E402
    cluster_embedding_map_kmeans,
    evaluate_probe_partition,
)
from control_feature_probe import SOURCES, FrozenSource  # noqa: E402

# Extra model IDs for the add-a-model rows (Q006 SAM2.1-large, Q007 DINOv3,
# Q008 segmentation-focused representation = Mask2Former pixel-decoder features).
EXTRA_SOURCES = {
    "sam2.1-large": "facebook/sam2.1-hiera-large",
    "dinov3": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "mask2former": "facebook/mask2former-swin-small-coco-instance",
}


class ExtendedSource(FrozenSource):
    """Adds SAM2.1-large (pyramid path) and DINOv3 (register-token aware) to the
    canonical FrozenSource, delegating every existing source to the parent so the
    227/253 protocol stays byte-identical for sam2.1-small/dinov2/clip/rgb/random."""

    def _load(self) -> None:
        if self.name == "sam2.1-large":
            if self.model is None:
                from rwtd_sam3.models.frozen_sam_pyramid_extractor import (
                    build_frozen_sam_pyramid_extractor,
                )
                self.model = build_frozen_sam_pyramid_extractor(
                    model_id=self.model_id, device=self.device, hf_token=None,
                    official_checkpoint_path=None,
                )
            return
        if self.name == "mask2former":
            if self.model is None:
                from transformers import AutoImageProcessor, Mask2FormerModel
                self.processor = AutoImageProcessor.from_pretrained(self.model_id)
                self.model = Mask2FormerModel.from_pretrained(self.model_id).to(self.device).eval()
            return
        super()._load()

    @torch.inference_mode()
    def extract(self, image):
        if self.name == "sam2.1-large":
            self._load()
            _, pyramid = self.model.extract_sam_pyramid(image.convert("RGB"))
            x = torch.from_numpy(pyramid["fpn_2"])[None]
            x = F.interpolate(x, size=self.grid, mode="bilinear", align_corners=False)
            x = F.normalize(x.float(), dim=1)
            return x[0].cpu().numpy().astype(np.float32)
        if self.name == "mask2former":
            self._load()
            inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items() if torch.is_tensor(v)}
            out = self.model(pixel_values=inputs["pixel_values"])
            # per-pixel mask-embedding space the segmentation head decodes masks from
            x = out.pixel_decoder_last_hidden_state  # [1, 256, H, W]
            x = F.interpolate(x.float(), size=self.grid, mode="bilinear", align_corners=False)
            x = F.normalize(x, dim=1)
            return x[0].detach().cpu().numpy().astype(np.float32)
        if self.name == "dinov3":
            self._load()
            inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items() if torch.is_tensor(v)}
            out = self.model(**inputs)
            tokens = out.last_hidden_state
            # DINOv3 ViT prepends CLS + register tokens; strip both before the grid.
            n_reg = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
            prefix = 1 + n_reg
            patch = tokens[:, prefix:]
            n = int(patch.shape[1])
            side = int(round(n ** 0.5))
            if side * side != n:
                raise RuntimeError(f"DINOv3: {n} patch tokens (prefix={prefix}) not square")
            x = patch.transpose(1, 2).reshape(patch.shape[0], patch.shape[2], side, side)
            x = F.interpolate(x.float(), size=self.grid, mode="bilinear", align_corners=False)
            x = F.normalize(x, dim=1)
            return x[0].detach().cpu().numpy().astype(np.float32)
        return super().extract(image)


IDS_FILE = Path("/tmp/ids253.txt")
DEFAULT_SOURCES = ["sam2.1-small", "dinov2", "clip", "rgb-lab-gabor", "random"]
GRID = (64, 64)
SEED = 0
METRIC = "cosine"
ALL_MODEL_IDS = {**SOURCES, **EXTRA_SOURCES}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES)
    ap.add_argument("--output-dir", default=str(
        ROOT / "outputs/rebuttal/feature_probe_controls_rwtd_fixed253"))
    args = ap.parse_args()
    out_dir = Path(args.output_dir)

    ids253 = [l.strip() for l in IDS_FILE.read_text().splitlines() if l.strip()]
    id_set = set(ids253)
    samples = [s for s in iter_rwtd_samples(split="all", dataset_id=str(ROOT / "datasets/RWTD"))
               if s.crop_name in id_set]
    assert len(samples) == len(ids253), f"expected {len(ids253)} got {len(samples)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for name in args.sources:
        src = ExtendedSource(name, ALL_MODEL_IDS.get(name, name), "cuda", SEED, GRID)
        for i, s in enumerate(samples):
            feat = src.extract(s.image)
            lab = cluster_embedding_map_kmeans(
                feat, num_clusters=2, metric=METRIC, max_iterations=25, tolerance=1e-4
            )
            r = evaluate_probe_partition(sample=s, coarsest_grid_label_map=lab)
            rows.append({
                "source": name, "model_id": src.model_id, "crop_name": s.crop_name,
                "miou": float(r.eval_miou), "ari": float(r.eval_ari),
                "grid_height": int(lab.shape[0]), "grid_width": int(lab.shape[1]), "seed": SEED,
            })
        done = [x for x in rows if x["source"] == name]
        print(f"{name}: n={len(done)} "
              f"mIoU={np.mean([x['miou'] for x in done]):.4f} "
              f"ARI={np.mean([x['ari'] for x in done]):.4f}", flush=True)

    by_source: dict[str, list[dict]] = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(r)
    summary = {
        "population": "official RWTD raw-256 (datasets/RWTD, split=all) restricted to common-253",
        "num_samples": len(samples),
        "evaluator": "feature-probe permutation-invariant mIoU-then-ARI (evaluate_probe_partition)",
        "note": "NOT the official no-aggregation instance evaluator; not comparable to proposal-route official_eval_common253.json",
        "protocol": {"clusters": 2, "metric": METRIC, "grid": list(GRID),
                     "upsample": "nearest", "max_iter": 25, "tol": 1e-4, "seed": SEED,
                     "label_access": "evaluation_only"},
        "sources": {name: {"num_samples": len(sr),
                           "mean_miou": float(np.mean([x["miou"] for x in sr])),
                           "mean_ari": float(np.mean([x["ari"] for x in sr]))}
                    for name, sr in by_source.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out_dir / "per_sample_metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    (out_dir / "config.json").write_text(json.dumps(
        {"sources": args.sources, "grid": list(GRID), "seed": SEED, "metric": METRIC,
         "ids_file": str(IDS_FILE), "dataset_root": str(ROOT / "datasets/RWTD"), "split": "all"},
        indent=2) + "\n")
    print("WROTE", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
