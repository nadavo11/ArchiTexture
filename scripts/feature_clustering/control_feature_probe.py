"""Run the frozen-feature probe against foundation and classical controls.

All sources are converted to the same ``[C,H,W]`` grid and passed through the
repository's deterministic two-means -> nearest-neighbour -> permutation-
invariant mIoU/ARI evaluator.  No labels are used during feature extraction or
clustering.  This is intentionally a standalone control runner: it does not
alter the registered SAM experiments.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rwtd_sam3.data.rwtd import RwtdDecodedDataset  # noqa: E402
from rwtd_sam3.eval.coarse_vs_fine_sam_scales import (  # noqa: E402
    _load_stage2_raw_samples,
)
from rwtd_sam3.models.sam3_coarse_vs_fine_scale_probe import (  # noqa: E402
    cluster_embedding_map_kmeans,
    evaluate_probe_partition,
)
from texturesam_v2.features import compute_texture_feature_map  # noqa: E402

LOGGER = logging.getLogger("control_feature_probe")


SOURCES = {
    "sam2.1-small": "facebook/sam2.1-hiera-small",
    "dinov2": "facebook/dinov2-small",
    "clip": "openai/clip-vit-base-patch32",
}


def _device(value: str) -> str:
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return value


class FrozenSource:
    def __init__(self, name: str, model_id: str, device: str, seed: int, grid: tuple[int, int]):
        self.name, self.model_id, self.device, self.seed, self.grid = name, model_id, device, seed, grid
        self.model: Any = None
        self.processor: Any = None

    def _load(self) -> None:
        if self.name in {"random", "rgb-lab-gabor"} or self.model is not None:
            return
        from transformers import AutoImageProcessor, AutoModel

        if self.name == "sam2.1-small":
            from rwtd_sam3.models.frozen_sam_pyramid_extractor import build_frozen_sam_pyramid_extractor
            self.model = build_frozen_sam_pyramid_extractor(
                model_id=self.model_id, device=self.device, hf_token=None, official_checkpoint_path=None
            )
        elif self.name == "clip":
            from transformers import CLIPVisionModel
            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = CLIPVisionModel.from_pretrained(self.model_id).to(self.device).eval()
        else:
            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = AutoModel.from_pretrained(self.model_id).to(self.device).eval()

    @staticmethod
    def _tokens_to_map(tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3:
            raise RuntimeError(f"Expected token tensor [B,N,C], got {tuple(tokens.shape)}")
        tokens = tokens[:, 1:]  # remove CLS; generic ViT controls have no spatial CLS signal
        n = int(tokens.shape[1])
        side = int(round(n ** 0.5))
        if side * side != n:
            raise RuntimeError(f"Cannot reshape {n} tokens to a square spatial grid")
        return tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], side, side)

    @torch.inference_mode()
    def extract(self, image: Image.Image) -> np.ndarray:
        self._load()
        if self.name == "random":
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
            return torch.randn((32, *self.grid), generator=generator).numpy().astype(np.float32)
        if self.name == "rgb-lab-gabor":
            arr = compute_texture_feature_map(np.asarray(image.convert("RGB"), dtype=np.uint8))
            x = torch.from_numpy(arr).permute(2, 0, 1)[None]
            return F.interpolate(x, size=self.grid, mode="bilinear", align_corners=False)[0].numpy()
        if self.name == "sam2.1-small":
            _, pyramid = self.model.extract_sam_pyramid(image.convert("RGB"))
            x = torch.from_numpy(pyramid["fpn_2"])[None]
            x = F.interpolate(x, size=self.grid, mode="bilinear", align_corners=False)
            x = F.normalize(x.float(), dim=1)
            return x[0].cpu().numpy().astype(np.float32)

        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items() if torch.is_tensor(v)}
        if self.name == "sam2.1-small":
            raw = self.model.get_image_embeddings(inputs["pixel_values"])[0]
            if raw.ndim == 4:
                x = raw
            else:
                raise RuntimeError(f"SAM2 returned unexpected embedding shape {tuple(raw.shape)}")
        else:
            out = self.model(**inputs)
            tokens = getattr(out, "last_hidden_state", None)
            if tokens is None:
                raise RuntimeError(f"{self.name} model did not expose last_hidden_state")
            x = self._tokens_to_map(tokens)
        x = F.interpolate(x.float(), size=self.grid, mode="bilinear", align_corners=False)
        x = F.normalize(x, dim=1)
        return x[0].detach().cpu().numpy().astype(np.float32)


def evaluate_source(source: FrozenSource, samples: Any, *, metric: str, seed: int) -> list[dict[str, Any]]:
    rows = []
    for sample_index in range(len(samples)):
        sample = samples[sample_index]
        features = source.extract(sample.image)
        labels = cluster_embedding_map_kmeans(
            features, num_clusters=2, metric=metric, max_iterations=25, tolerance=1e-4
        )
        result = evaluate_probe_partition(sample=sample, coarsest_grid_label_map=labels)
        rows.append({
            "source": source.name,
            "model_id": source.model_id,
            "sample_index": int(sample.index),
            "crop_name": sample.crop_name,
            "miou": result.eval_miou,
            "ari": result.eval_ari,
            "grid_height": int(labels.shape[0]),
            "grid_width": int(labels.shape[1]),
            "seed": int(seed),
        })
        if (sample_index + 1) % 10 == 0:
            LOGGER.info("%s: %d/%d", source.name, sample_index + 1, len(samples))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--dataset-id", default="aviadcohz/RWTD")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sources", nargs="+", default=list(SOURCES) + ["random", "rgb-lab-gabor"],
                        choices=tuple(SOURCES) + ("random", "rgb-lab-gabor"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--grid-height", type=int, default=64)
    parser.add_argument("--grid-width", type=int, default=64)
    parser.add_argument("--metric", choices=("cosine", "euclidean"), default="cosine")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)
    requested = args.limit
    samples = RwtdDecodedDataset(split=args.split, dataset_id=args.dataset_id, cache_dir=args.cache_dir,
                                 limit=requested, length=requested)
    resolved_id = args.dataset_id
    rows: list[dict[str, Any]] = []
    for name in args.sources:
        source = FrozenSource(name, SOURCES.get(name, name), device, args.seed, (args.grid_height, args.grid_width))
        try:
            rows.extend(evaluate_source(source, samples, metric=args.metric, seed=args.seed))
        except Exception as exc:
            LOGGER.exception("Source failed: %s", name)
            (out_dir / f"{name.replace('.', '_')}_failure.json").write_text(json.dumps({"error": repr(exc)}, indent=2))
            raise
    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_source.setdefault(row["source"], []).append(row)
    summary = {"dataset_id": resolved_id, "split": args.split, "num_samples": len(samples),
               "sources": {}, "protocol": {"clusters": 2, "metric": args.metric,
               "grid": [args.grid_height, args.grid_width], "upsample": "nearest",
               "assignment": "permutation_invariant_mIoU_then_ARI", "seed": args.seed,
               "label_access": "evaluation_only"}}
    for name, source_rows in by_source.items():
        summary["sources"][name] = {"num_samples": len(source_rows),
                                     "mean_miou": float(np.mean([r["miou"] for r in source_rows])),
                                     "mean_ari": float(np.mean([r["ari"] for r in source_rows]))}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out_dir / "per_sample_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    LOGGER.info("Wrote %s and %s", out_dir / "summary.json", out_dir / "per_sample_metrics.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
