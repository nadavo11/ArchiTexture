#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/galoren/TextureSAM-v2"
RWTD_ROOT="$ROOT/data/rwtd_kaust256_clean"
SAM2_ROOT="/home/galoren/TextureSAM_upstream_20260303/sam2"
CKPT="/home/galoren/TextureSAM_upstream_assets/checkpoints/checkpoints/sam2.1_hiera_small_0.3.pt"
MODEL_CFG="configs/sam2.1/sam2.1_hiera_s.yaml"
CONDA_ENV="${CONDA_ENV:-openworldsam}"
DEVICE="${DEVICE:-cuda}"
PY_RUN=(conda run -n "$CONDA_ENV" python)

BASE_PROMPT="$ROOT/reports/repro_upstream_eval/official_0p3_promptstyle"
EXISTING_DENSE="$ROOT/reports/repro_upstream_eval/v5_prompt_masks_official"

RUN_ROOT="$ROOT/reports/strict_ptd_v11_multibank"
PASS_ROOT="$RUN_ROOT/overnight_passes"
MULTIBANK_ROOT="$RUN_ROOT/overnight_multibank_promptstyle"
FULL_ROOT="$RUN_ROOT/full256"

V9_MASKS="$ROOT/reports/strict_ptd_v9_v7v8_on_official0p3/strict_ptd_v9_v7_v8_gate/masks"

mkdir -p "$PASS_ROOT" "$FULL_ROOT"

ts() { date +"%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(ts)] $*"; }

log "Runtime: conda_env=${CONDA_ENV}, device=${DEVICE}"
log "v11 overnight run started"

# Optional additional SAM passes (CPU-heavy). Use --resume to continue if interrupted.
P1="$PASS_ROOT/pass_p96_iou0p70_stab0p05"
P2="$PASS_ROOT/pass_p64_iou0p60_stab0p00"
mkdir -p "$P1" "$P2"

log "Running extra SAM pass 1 (p96 / iou0.70 / stab0.05)"
"${PY_RUN[@]}" -u "$ROOT/scripts/run_official_texturesam_inference.py" \
  --sam2-root "$SAM2_ROOT" \
  --images-dir "$RWTD_ROOT/images" \
  --checkpoint "$CKPT" \
  --model-cfg "$MODEL_CFG" \
  --out-dir "$P1" \
  --device "$DEVICE" \
  --points-per-side 96 \
  --pred-iou-thresh 0.70 \
  --stability-score-thresh 0.05 \
  --mask-threshold 0.0 \
  --resume \
  --log-every 8

log "Running extra SAM pass 2 (p64 / iou0.60 / stab0.00)"
"${PY_RUN[@]}" -u "$ROOT/scripts/run_official_texturesam_inference.py" \
  --sam2-root "$SAM2_ROOT" \
  --images-dir "$RWTD_ROOT/images" \
  --checkpoint "$CKPT" \
  --model-cfg "$MODEL_CFG" \
  --out-dir "$P2" \
  --device "$DEVICE" \
  --points-per-side 64 \
  --pred-iou-thresh 0.60 \
  --stability-score-thresh 0.00 \
  --mask-threshold 0.0 \
  --resume \
  --log-every 8

log "Building merged prompt-style multibank"
"${PY_RUN[@]}" "$ROOT/scripts/build_promptstyle_multibank.py" \
  --out-root "$MULTIBANK_ROOT" \
  --source-root "$BASE_PROMPT" \
  --source-root "$EXISTING_DENSE" \
  --source-root "$P1" \
  --source-root "$P2" \
  --clear-out \
  --min-area 16

log "Running v11 dense rescue (conservative)"
"${PY_RUN[@]}" -u "$ROOT/scripts/run_strict_ptd_v11_dense_rescue.py" \
  --rwtd-root "$RWTD_ROOT" \
  --dense-prompt-masks-root "$MULTIBANK_ROOT" \
  --v9-masks-root "$V9_MASKS" \
  --out-root "$FULL_ROOT/v11_dense_rescue_conservative"

log "Running v11 dense rescue (permissive)"
"${PY_RUN[@]}" -u "$ROOT/scripts/run_strict_ptd_v11_dense_rescue.py" \
  --rwtd-root "$RWTD_ROOT" \
  --dense-prompt-masks-root "$MULTIBANK_ROOT" \
  --v9-masks-root "$V9_MASKS" \
  --out-root "$FULL_ROOT/v11_dense_rescue_permissive" \
  --cov9-low 0.55 \
  --cov-gain-min 0.03 \
  --prec-best-min 0.15 \
  --score-margin -0.05 \
  --area-ratio-min 0.02 \
  --area-ratio-max 3.0

log "Summarizing overnight v11 runs"
"${PY_RUN[@]}" - << 'PY'
import json
from pathlib import Path

root = Path("/home/galoren/TextureSAM-v2/reports/strict_ptd_v11_multibank/full256")
paths = {
    "conservative": root / "v11_dense_rescue_conservative" / "strict_ptd_v11_dense_rescue" / "summary.json",
    "permissive": root / "v11_dense_rescue_permissive" / "strict_ptd_v11_dense_rescue" / "summary.json",
}
out = {}
for k, p in paths.items():
    if p.exists():
        d = json.loads(p.read_text())
        out[k] = {
            "path": str(p),
            "v11_miou": d["metrics"]["v11_miou"],
            "v11_ari": d["metrics"]["v11_ari"],
            "delta_miou_vs_v9": d["metrics"]["delta_miou_vs_v9"],
            "delta_ari_vs_v9": d["metrics"]["delta_ari_vs_v9"],
            "switched_count": d["switching"]["switched_count"],
        }
summary = root / "overnight_v11_summary.json"
summary.write_text(json.dumps(out, indent=2, sort_keys=True))
print(json.dumps(out, indent=2, sort_keys=True))
print(f"wrote: {summary}")
PY

log "v11 overnight run finished"
