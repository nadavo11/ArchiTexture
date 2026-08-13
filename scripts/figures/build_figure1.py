#!/usr/bin/env python3
"""Build main-paper Figure 1 from the verified primary feature diagnostic.

The top row is computed here by *calling the same functions as the primary
feature experiment* (`scripts/feature_clustering/run_fixed253_feature_controls.py`):

    Sam2FrozenPyramidFeatureExtractor(facebook/sam2.1-hiera-small)
      -> pyramid["fpn_2"]  in R^{256x64x64}   (native; no spatial resize)
      -> per-location L2 normalization
      -> cluster_embedding_map_kmeans(K=2, cosine, max_iter=25, tol=1e-4)
      -> upsample_label_map_to_image(mode="nearest")
      -> evaluate_probe_partition  (permutation-invariant mIoU-then-ARI)

The bottom row uses the registered deployed proposal bank and the deployed
outputs. Nothing on either row is an approximation.

The PCA projection is *visualization only*. Clustering always consumes the full
256-channel tensor; the 3-channel image is never an input to anything.

Usage:
  python scripts/figures/build_figure1.py --image-id 15 \
      --out paper/figures/fig_overview.png \
      --trace paper/figures/fig_overview_trace.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
FC = ROOT / "scripts/feature_clustering"
for p in (str(FC / "src"), str(FC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.insert(0, str(ROOT / "artifact/figure_campaign_round2/_work"))

from rwtd_sam3.data.rwtd import iter_rwtd_samples  # noqa: E402
from rwtd_sam3.models.frozen_sam_pyramid_extractor import (  # noqa: E402
    build_frozen_sam_pyramid_extractor,
)
from rwtd_sam3.models.sam3_coarse_vs_fine_scale_probe import (  # noqa: E402
    cluster_embedding_map_kmeans,
    evaluate_probe_partition,
    upsample_label_map_to_image,
)
from exact_render import (ACCENT, DATA, Dump, GT_ACCENT, HAIR, INK, MUTED, PAPER,  # noqa: E402
                          align, bank_grid, draw_mask, draw_outline, edge, font, image_rgb)

MODEL_ID = "facebook/sam2.1-hiera-small"
GRID = (64, 64)
K = 2
METRIC = "cosine"
MAX_ITER = 25
TOL = 1e-4
BANK = ROOT / "external/gal_binary_handoff_working/gal_deployed_binary_handoff/proposal_bank/payload"
BANK_DIGEST = "bbee5007889dd274855a63be33c52a561cbae9152e4e766750458acd0530224c"
PREDICTIONS = ROOT / "external/gal_binary_handoff_working/gal_deployed_binary_handoff/predictions/masks"
BEST_SINGLE = ROOT / "artifact/figure_campaign/_work/bank_readout"

L1 = "Level 1 — Primary diagnostic: is the texture partition accessible in frozen features?"
L2 = "Level 2 — Proposal analysis: is a suitable mask available, and is it used automatically?"
SUP_TOP = "No fitting to RWTD labels; GT only for label matching/scoring"
SUP_AVAIL = "GT used only after frozen proposal generation"
SUP_AUTO = "Generated-partition supervision; no RWTD GT at prediction"


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_array(a: np.ndarray) -> str:
    x = np.ascontiguousarray(a)
    return hashlib.sha256(x.tobytes() + str(x.shape).encode() + str(x.dtype).encode()).hexdigest()


# --------------------------------------------------------------- verified top row
def run_feature_diagnostic(image_id: str, device: str = "cuda") -> dict:
    sample = next(s for s in iter_rwtd_samples(split="all", dataset_id=str(ROOT / "datasets/RWTD"))
                  if s.crop_name == str(image_id))
    model = build_frozen_sam_pyramid_extractor(model_id=MODEL_ID, device=device, hf_token=None,
                                               official_checkpoint_path=None)
    with torch.inference_mode():
        _, pyramid = model.extract_sam_pyramid(sample.image.convert("RGB"))
    raw = torch.from_numpy(pyramid["fpn_2"])
    native = tuple(int(v) for v in raw.shape)
    if native != (256, 64, 64):
        raise SystemExit(f"fpn_2 shape {native} is not the verified [256,64,64]; refusing to draw.")
    # identity for SAM2.1-small; kept so the call chain matches the primary runner exactly
    aligned = F.interpolate(raw[None], size=GRID, mode="bilinear", align_corners=False)
    identity = bool(torch.equal(raw, aligned[0]))
    feat = F.normalize(aligned.float(), dim=1)[0].cpu().numpy().astype(np.float32)

    labels64 = cluster_embedding_map_kmeans(feat, num_clusters=K, metric=METRIC,
                                            max_iterations=MAX_ITER, tolerance=TOL)
    result = evaluate_probe_partition(sample=sample, coarsest_grid_label_map=labels64)
    resized = upsample_label_map_to_image(labels64, image_size=(sample.height, sample.width))
    if not np.array_equal(resized, result.image_space_label_map):
        raise SystemExit("resized label map differs from the evaluator's; refusing to draw.")

    swapped = result.assignment_used.startswith("cluster_1->texture_a")
    disp64 = (labels64 == (1 if swapped else 0))
    disp = (resized == (1 if swapped else 0))
    if not np.array_equal(disp, np.asarray(result.prediction_a, dtype=bool)):
        raise SystemExit("drawn partition is not the scored partition; refusing to draw.")

    vec = feat.reshape(256, -1).T
    x = vec - vec.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    y = x @ vt[:3].T
    lo, hi = np.percentile(y, 2, axis=0), np.percentile(y, 98, axis=0)
    pca = ((np.clip((y - lo) / np.maximum(hi - lo, 1e-6), 0, 1)).reshape(64, 64, 3) * 255).astype(np.uint8)

    return {"sample": sample, "feat": feat, "native": native, "identity": identity,
            "labels64": labels64, "cluster64": disp64, "partition": disp, "pca": pca,
            "miou": float(result.eval_miou), "ari": float(result.eval_ari),
            "assignment": result.assignment_used}


# --------------------------------------------------------------- drawing
def cell(arr, size, nearest=False):
    im = Image.fromarray(np.asarray(arr, np.uint8))
    return im.resize((size, size), Image.NEAREST if nearest else Image.LANCZOS)


def coarse_panel(mask64: np.ndarray, size: int) -> Image.Image:
    c = np.full((64, 64, 3), 247.0)
    col = np.array(ACCENT, np.float32)
    c[mask64] = col * 0.40 + 247.0 * 0.60
    c[edge(mask64, 1)] = col
    return cell(np.clip(c, 0, 255).astype(np.uint8), size, nearest=True)


def build(image_id: str, out_png: Path, trace_path: Path, device: str = "cuda",
          tile: int = 190) -> dict:
    fd = run_feature_diagnostic(image_id, device=device)
    img = image_rgb(image_id)
    gt = np.asarray(Image.open(DATA / "labels" / f"{image_id}.png")) > 0
    d = Dump(image_id)
    props = d.proposals
    bank_img, kept = bank_grid(img, props, tile, cols=5, max_cells=15)
    bs_path = BEST_SINGLE / image_id / "best_single.png"
    best = (np.asarray(Image.open(bs_path).convert("L")) > 127) if bs_path.exists() else None
    auto = np.asarray(Image.open(PREDICTIONS / f"{image_id}.png").convert("L")) > 127

    top = [("Input", cell(img, tile)),
           ("Ground truth", cell(draw_outline(img, gt, GT_ACCENT), tile)),
           ("Frozen features\nPCA visualization, 64×64", cell(fd["pca"], tile, nearest=True)),
           ("Two-cluster map\n64×64", coarse_panel(fd["cluster64"], tile)),
           ("Resized partition", cell(draw_mask(img, fd["partition"], ACCENT), tile))]
    bottom = [("Input", cell(img, tile)),
              ("Frozen proposal bank", Image.fromarray(bank_img).resize((tile, tile), Image.LANCZOS)),
              ("Best available mask", cell(draw_mask(img, align(best, gt), ACCENT), tile)
               if best is not None else None),
              ("Automatic output", cell(draw_mask(img, align(auto, gt), ACCENT), tile))]

    gap, pad = 10, 22
    lab_h, head_h, sup_h = 34, 26, 18
    width = pad * 2 + 5 * tile + 4 * gap
    height = pad + head_h + sup_h + lab_h + tile + 30 + head_h + sup_h + lab_h + tile + 2 * sup_h + pad + 8
    im = Image.new("RGB", (width, height), PAPER)
    dr = ImageDraw.Draw(im)
    f_head, f_lab, f_sup = font(14), font(12), font(11)

    y = pad
    dr.text((pad, y), L1, fill=INK, font=f_head)
    y += head_h - 6
    dr.text((pad, y), SUP_TOP, fill=MUTED, font=f_sup)
    y += sup_h + 6
    dr.line([(pad, y), (width - pad, y)], fill=HAIR)
    y += 6
    ytop = y + lab_h
    for i, (name, panel) in enumerate(top):
        x = pad + i * (tile + gap)
        if panel is not None:
            im.paste(panel, (x, ytop))
        parts = name.split("\n")
        for k, part in enumerate(parts):
            yy = ytop - 8 - (len(parts) - 1 - k) * 13
            dr.text((x, yy), part, fill=INK if k == 0 else MUTED,
                    font=f_lab if k == 0 else f_sup, anchor="ls")
    y = ytop + tile + 26

    dr.text((pad, y), L2, fill=INK, font=f_head)
    y += head_h - 6
    dr.line([(pad, y + 12), (width - pad, y + 12)], fill=HAIR)
    y += sup_h + 12
    ybot = y + lab_h
    for i, (name, panel) in enumerate(bottom):
        x = pad + i * (tile + gap)
        if panel is not None:
            im.paste(panel, (x, ybot))
        else:
            dr.rectangle([x, ybot, x + tile - 1, ybot + tile - 1], outline=HAIR)
        dr.text((x, ybot - 8), name, fill=INK, font=f_lab, anchor="ls")
    # supervision notes under the two panels they apply to
    xa = pad + 2 * (tile + gap)
    xb = pad + 3 * (tile + gap)
    dr.text((xa, ybot + tile + 7), SUP_AVAIL, fill=MUTED, font=f_sup, anchor="la")
    dr.text((xb, ybot + tile + 7 + 14), SUP_AUTO, fill=MUTED, font=f_sup, anchor="la")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png, dpi=(400, 400))
    im.convert("RGB").save(out_png.with_suffix(".pdf"), "PDF", resolution=400)

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        commit = ""
    trace = {
        "image_id": str(image_id),
        "input_image_path": str((DATA / "images" / f"{image_id}.jpg").relative_to(ROOT)),
        "input_image_sha256": sha_file(DATA / "images" / f"{image_id}.jpg"),
        "gt_path": str((DATA / "labels" / f"{image_id}.png").relative_to(ROOT)),
        "gt_sha256": sha_file(DATA / "labels" / f"{image_id}.png"),
        "model_id": MODEL_ID,
        "adapter": "Sam2FrozenPyramidFeatureExtractor",
        "feature_tensor_key": "fpn_2",
        "feature_tensor_shape": list(fd["native"]),
        "spatial_alignment_is_identity_for_sam_small": fd["identity"],
        "feature_tensor_sha256": sha_array(fd["feat"]),
        "cluster_map_64_sha256": sha_array(fd["labels64"]),
        "resized_partition_sha256": sha_array(fd["partition"].astype(np.uint8)),
        "clustering": {"k": K, "metric": METRIC, "max_iterations": MAX_ITER, "tolerance": TOL,
                       "init": "deterministic farthest-point", "restarts": 0,
                       "resize": "nearest-neighbour on the integer label map"},
        "miou": fd["miou"],
        "ari": fd["ari"],
        "gt_assignment_selected": fd["assignment"],
        "proposal_bank_root": str(BANK.relative_to(ROOT)),
        "proposal_bank_content_digest": BANK_DIGEST,
        "proposal_bank_image_id": str(image_id),
        "proposal_count": int(len(props)),
        "proposals_shown": [int(i) for i in kept],
        "proposal_visual_reduction": "representative subset, greedy IoU<0.70 in bank order; "
                                     "visualization only, the pipeline always uses the full bank",
        "best_available_mask_path": str(bs_path.relative_to(ROOT)) if bs_path.exists() else "",
        "automatic_output_path": str((PREDICTIONS / f"{image_id}.png").relative_to(ROOT)),
        "automatic_output_sha256": sha_file(PREDICTIONS / f"{image_id}.png"),
        "figure_path": str(out_png.relative_to(ROOT)),
        "figure_sha256": sha_file(out_png),
        "pca_note": "visualization only; clustering consumes the full 256-channel tensor",
        "git_commit": commit,
    }
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(json.dumps(trace, indent=2) + "\n")
    return trace


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image-id", default="15")
    ap.add_argument("--out", default=str(ROOT / "paper/figures/fig_overview.png"))
    ap.add_argument("--trace", default=str(ROOT / "paper/figures/fig_overview_trace.json"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    t = build(a.image_id, Path(a.out), Path(a.trace), device=a.device)
    print(json.dumps({k: t[k] for k in ("image_id", "feature_tensor_shape",
                                        "spatial_alignment_is_identity_for_sam_small",
                                        "cluster_map_64_sha256", "miou", "ari",
                                        "figure_path")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
