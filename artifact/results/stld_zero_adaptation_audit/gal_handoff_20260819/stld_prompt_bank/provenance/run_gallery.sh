#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/galoren/TextureSAM-v2"
SITE_ROOT="/home/galoren/rwtd_miner_public_site"
EXP_ROOT="/home/galoren/TextureSAM-v2/experiments/khan_synthetic_gallery_20260312"
SOURCE_EXP="/home/galoren/TextureSAM-v2/experiments/khan_stld_parallel_20260312"

CONDA_ENV="${CONDA_ENV:-openworldsam}"
PY_RUN=(conda run --no-capture-output -n "$CONDA_ENV" python)

TEXTURES_ROOT="${TEXTURES_ROOT:-$SOURCE_EXP/assets/extracted/textures}"
SHAPES_ROOT="${SHAPES_ROOT:-$SOURCE_EXP/assets/extracted/original}"
PTD_ROOT="${PTD_ROOT:-$SOURCE_EXP/results_full/brodatz_native_ptd80k20k}"
PTD_ENCODER="${PTD_ENCODER:-$SOURCE_EXP/results_full/models/ptd_encoder.pt}"

NUM_IMAGES="${NUM_IMAGES:-200}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
POINTS_PER_SIDE="${POINTS_PER_SIDE:-24}"
DEVICE="${DEVICE:-cuda}"
SEED="${SEED:-1337}"

SHAPE_SPLIT_ROOT="$EXP_ROOT/assets/shape_split"
TRAIN_SHAPES="$SHAPE_SPLIT_ROOT/train"
TEST_SHAPES="$SHAPE_SPLIT_ROOT/test"
BENCH_ROOT="$EXP_ROOT/benchmark"
INFER_ROOT="$EXP_ROOT/infer_official_0p3_p${POINTS_PER_SIDE}"
PROMPT_ROOT="$EXP_ROOT/promptstyle"
UNION_ROOT="$EXP_ROOT/union_masks"
MODEL_ROOT="$EXP_ROOT/models"
EVAL_ROOT="$EXP_ROOT/eval"
DIRECT_EVAL_ROOT="$EXP_ROOT/direct_eval"
SUMMARY_JSON="$EXP_ROOT/comparison_summary.json"

SAM2_ROOT="/home/galoren/TextureSAM_upstream_20260303/sam2"
CKPT="/home/galoren/TextureSAM_upstream_assets/checkpoints/checkpoints/sam2.1_hiera_small_0.3.pt"
MODEL_CFG="configs/sam2.1/sam2.1_hiera_s.yaml"

DOCS_SUBDIR="khan_synthetic_gallery"

ts() { date +"%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(ts)] $*"; }

mkdir -p "$EXP_ROOT" "$MODEL_ROOT" "$SHAPE_SPLIT_ROOT"

if [[ ! -d "$TRAIN_SHAPES" || ! -d "$TEST_SHAPES" ]]; then
  log "creating deterministic MPEG-7 train/test shape split"
  rm -rf "$TRAIN_SHAPES" "$TEST_SHAPES"
  mkdir -p "$TRAIN_SHAPES" "$TEST_SHAPES"
  "${PY_RUN[@]}" - <<'PY' "$SHAPES_ROOT" "$TRAIN_SHAPES" "$TEST_SHAPES"
from pathlib import Path
import os
import hashlib
import sys

src = Path(sys.argv[1])
train = Path(sys.argv[2])
test = Path(sys.argv[3])
paths = sorted(
    p for pat in ("*.gif", "*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    for p in src.rglob(pat)
    if p.is_file()
)
if not paths:
    raise SystemExit(f"No shapes found under {src}")
for path in paths:
    digest = int(hashlib.sha1(path.name.encode("utf-8")).hexdigest()[:8], 16) % 10
    dst_dir = test if digest < 2 else train
    dst = dst_dir / path.name
    rel = os.path.relpath(path, start=dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(rel)
print({"total": len(paths), "train": len(list(train.iterdir())), "test": len(list(test.iterdir()))})
PY
fi

log "building held-out Khan/STLD synthetic benchmark"
"${PY_RUN[@]}" "$ROOT/scripts/build_khan_synthetic_benchmark.py" \
  --textures-root "$TEXTURES_ROOT" \
  --shape-root "$TEST_SHAPES" \
  --out-root "$BENCH_ROOT" \
  --num-images "$NUM_IMAGES" \
  --image-size "$IMAGE_SIZE" \
  --seed "$SEED"

log "running frozen proposal-bank inference on synthetic benchmark"
"${PY_RUN[@]}" -u "$ROOT/scripts/run_official_texturesam_inference.py" \
  --sam2-root "$SAM2_ROOT" \
  --images-dir "$BENCH_ROOT/images" \
  --checkpoint "$CKPT" \
  --model-cfg "$MODEL_CFG" \
  --out-dir "$INFER_ROOT" \
  --device "$DEVICE" \
  --points-per-side "$POINTS_PER_SIDE" \
  --pred-iou-thresh 0.8 \
  --stability-score-thresh 0.2 \
  --mask-threshold 0.0 \
  --resume \
  --log-every 25

log "building prompt-style proposal bank"
"${PY_RUN[@]}" "$ROOT/scripts/build_promptstyle_multibank.py" \
  --out-root "$PROMPT_ROOT" \
  --source-root "$INFER_ROOT" \
  --clear-out \
  --min-area 16

log "building proposal-union baseline masks"
"${PY_RUN[@]}" "$ROOT/scripts/build_prompt_union_masks.py" \
  --prompt-root "$PROMPT_ROOT" \
  --out-root "$UNION_ROOT" \
  --clear-out

log "running ArchiTexture on held-out synthetic benchmark"
"${PY_RUN[@]}" -u "$ROOT/scripts/run_strict_ptd_v2.py" \
  --rwtd-root "$BENCH_ROOT" \
  --prompt-masks-root "$PROMPT_ROOT" \
  --baseline-masks-root "$UNION_ROOT" \
  --out-root "$EVAL_ROOT" \
  --ptd-root "$PTD_ROOT" \
  --ptd-encoder-ckpt "$PTD_ENCODER" \
  --ptd-learned-bundle "$MODEL_ROOT/ptd_learned_split.pkl" \
  --ptd-learned-metrics-json "$MODEL_ROOT/ptd_learned_split_metrics.json" \
  --train-if-missing \
  --synthetic-samples 1600 \
  --synthetic-image-size "$IMAGE_SIZE" \
  --synthetic-layout "mpeg7_shapes" \
  --synthetic-shape-mask-root "$TRAIN_SHAPES" \
  --seed "$SEED"

log "writing synthetic benchmark comparison summary"
"${PY_RUN[@]}" - <<'PY' "$EVAL_ROOT/strict_ptd_learned/summary.json" "$BENCH_ROOT/benchmark_summary.json" "$SUMMARY_JSON"
import json
import sys
from pathlib import Path

run = json.loads(Path(sys.argv[1]).read_text())
bench = json.loads(Path(sys.argv[2]).read_text())
out = {
    "benchmark": {
        "path": str(Path(sys.argv[2]).parent),
        "num_images": int(bench["num_images"]),
        "image_size": int(bench["image_size"]),
        "shape_root": bench["shape_root"],
    },
    "architexture": {
        "miou": float(run["v2_miou"]),
        "ari": float(run["v2_ari"]),
    },
    "proposal_union": {
        "miou": float(run["baseline_miou"]),
        "ari": float(run["baseline_ari"]),
    },
    "delta": {
        "miou": float(run["delta_miou_vs_baseline"]),
        "ari": float(run["delta_ari_vs_baseline"]),
    },
}
Path(sys.argv[3]).write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
PY

log "evaluating direct STLD foreground metrics"
"${PY_RUN[@]}" "$ROOT/scripts/eval_stld_direct.py" \
  --benchmark-root "$BENCH_ROOT" \
  --proposal-union-root "$UNION_ROOT" \
  --handcrafted-root "$EVAL_ROOT/strict_handcrafted/masks" \
  --heuristic-root "$EVAL_ROOT/strict_ptd_heuristic/masks" \
  --learned-root "$EVAL_ROOT/strict_ptd_learned/masks" \
  --out-root "$DIRECT_EVAL_ROOT"

log "publishing synthetic gallery into docs"
"${PY_RUN[@]}" "$ROOT/scripts/publish_khan_synthetic_gallery.py" \
  --site-root "$SITE_ROOT/docs" \
  --out-subdir "$DOCS_SUBDIR" \
  --images-dir "$BENCH_ROOT/images" \
  --gt-dir "$BENCH_ROOT/labels" \
  --proposal-union-masks "$UNION_ROOT" \
  --handcrafted-masks "$EVAL_ROOT/strict_handcrafted/masks" \
  --heuristic-masks "$EVAL_ROOT/strict_ptd_heuristic/masks" \
  --architexture-masks "$EVAL_ROOT/strict_ptd_learned/masks" \
  --per-image-csv "$DIRECT_EVAL_ROOT/direct_foreground_per_image.csv" \
  --summary-json "$DIRECT_EVAL_ROOT/direct_foreground_summary.json" \
  --metadata-csv "$EVAL_ROOT/strict_ptd_learned/per_image.csv" \
  --page-title "ArchiTexture STLD Synthetic Diagnostic Explorer" \
  --hero-kicker "ArchiTexture | STLD Synthetic Diagnostic Explorer" \
  --subtitle "STLD (Shape-Tailored Local Descriptors): a held-out Brodatz + MPEG-7 synthetic benchmark. Same frozen proposal bank, then learned consolidation into one coherent region, scored directly against the canonical foreground mask." \
  --home-href "../index.html"

log "publishing synthetic gallery into repo root mirror"
"${PY_RUN[@]}" "$ROOT/scripts/publish_khan_synthetic_gallery.py" \
  --site-root "$SITE_ROOT" \
  --out-subdir "$DOCS_SUBDIR" \
  --images-dir "$BENCH_ROOT/images" \
  --gt-dir "$BENCH_ROOT/labels" \
  --proposal-union-masks "$UNION_ROOT" \
  --handcrafted-masks "$EVAL_ROOT/strict_handcrafted/masks" \
  --heuristic-masks "$EVAL_ROOT/strict_ptd_heuristic/masks" \
  --architexture-masks "$EVAL_ROOT/strict_ptd_learned/masks" \
  --per-image-csv "$DIRECT_EVAL_ROOT/direct_foreground_per_image.csv" \
  --summary-json "$DIRECT_EVAL_ROOT/direct_foreground_summary.json" \
  --metadata-csv "$EVAL_ROOT/strict_ptd_learned/per_image.csv" \
  --page-title "ArchiTexture STLD Synthetic Diagnostic Explorer" \
  --hero-kicker "ArchiTexture | STLD Synthetic Diagnostic Explorer" \
  --subtitle "STLD (Shape-Tailored Local Descriptors): a held-out Brodatz + MPEG-7 synthetic benchmark. Same frozen proposal bank, then learned consolidation into one coherent region, scored directly against the canonical foreground mask." \
  --home-href "../index.html"

log "completed synthetic gallery build: $SITE_ROOT/docs/$DOCS_SUBDIR/index.html"
