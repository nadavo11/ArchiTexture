#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "usage: $0 <dataset_root> <promptstyle_root> <baseline_masks_root> <out_root>" >&2
  exit 1
fi

ROOT="<HOME>"
CONDA_ENV="${CONDA_ENV:-openworldsam}"
PY_RUN=(conda run -n "$CONDA_ENV" python)

DATA_ROOT="$1"
PROMPT_ROOT="$2"
BASELINE_ROOT="$3"
OUT_ROOT="$4"

CORE_CKPT="${CORE_CKPT:-$ROOT/artifacts/ptd_encoder_small_pre_ring.pt}"
CORE_BUNDLE="${CORE_BUNDLE:-$ROOT/artifacts/ptd_learned_small_pre_ring.pkl}"
CORE_BUNDLE_METRICS="${CORE_BUNDLE_METRICS:-$ROOT/artifacts/ptd_learned_small_pre_ring_metrics.json}"
CORE_BACKBONE="${CORE_BACKBONE:-convnext_small}"

ACUTE_CKPT="${ACUTE_CKPT:-$ROOT/artifacts/ptd_convnext_tiny.pt}"
ACUTE_V8_BUNDLE="${ACUTE_V8_BUNDLE:-$ROOT/artifacts/ptd_v8_partition_bundle_sanitized_cuda.pkl}"
ACUTE_BUNDLE="${ACUTE_BUNDLE:-$ROOT/artifacts/ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl}"
ACUTE_BUNDLE_METRICS="${ACUTE_BUNDLE_METRICS:-$ROOT/artifacts/ptd_acute_rescue_repairmix_s256_safe_logreg_candidate_metrics.json}"

STAGEA_ROOT="$OUT_ROOT/stageA_release"
ACUTE_ROOT="$OUT_ROOT/acute_release"
STAGEA_EXPORT="$OUT_ROOT/stageA_release_official"
ACUTE_EXPORT="$OUT_ROOT/acute_release_official"
STAGEA_EVAL="$OUT_ROOT/stageA_release_eval.json"
ACUTE_EVAL="$OUT_ROOT/acute_release_eval.json"
SUMMARY_JSON="$OUT_ROOT/release_transfer_summary.json"

mkdir -p "$OUT_ROOT"

ts() { date +"%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(ts)] $*"; }

log "release transfer start"
log "dataset_root=$DATA_ROOT"
log "prompt_root=$PROMPT_ROOT"

"${PY_RUN[@]}" "$ROOT/scripts/run_strict_ptd_v2.py" \
  --rwtd-root "$DATA_ROOT" \
  --prompt-masks-root "$PROMPT_ROOT" \
  --baseline-masks-root "$BASELINE_ROOT" \
  --out-root "$STAGEA_ROOT" \
  --ptd-encoder-ckpt "$CORE_CKPT" \
  --ptd-learned-bundle "$CORE_BUNDLE" \
  --ptd-learned-metrics-json "$CORE_BUNDLE_METRICS" \
  --ptd-backbone "$CORE_BACKBONE"

"${PY_RUN[@]}" "$ROOT/scripts/run_texturesam2_acute_learned_rescue.py" \
  --rwtd-root "$DATA_ROOT" \
  --dense-prompt-masks-root "$PROMPT_ROOT" \
  --v9-masks-root "$STAGEA_ROOT/strict_ptd_learned/masks" \
  --out-root "$ACUTE_ROOT" \
  --ptd-checkpoint "$ACUTE_CKPT" \
  --ptd-v8-bundle "$ACUTE_V8_BUNDLE" \
  --bundle-path "$ACUTE_BUNDLE" \
  --bundle-metrics-json "$ACUTE_BUNDLE_METRICS"

"${PY_RUN[@]}" "$ROOT/scripts/export_single_masks_as_official.py" \
  --src-masks-dir "$STAGEA_ROOT/strict_ptd_learned/masks" \
  --dst-dir "$STAGEA_EXPORT" \
  --clear-dst

"${PY_RUN[@]}" "$ROOT/scripts/export_single_masks_as_official.py" \
  --src-masks-dir "$ACUTE_ROOT/texturesam2_acute_learned_rescue/masks" \
  --dst-dir "$ACUTE_EXPORT" \
  --clear-dst

"${PY_RUN[@]}" "$ROOT/scripts/eval_texturebench_generic.py" \
  --pred-folder "$STAGEA_EXPORT" \
  --gt-folder "$DATA_ROOT/labels" \
  --upstream-root "<HOME>" \
  --out-json "$STAGEA_EVAL"

"${PY_RUN[@]}" "$ROOT/scripts/eval_texturebench_generic.py" \
  --pred-folder "$ACUTE_EXPORT" \
  --gt-folder "$DATA_ROOT/labels" \
  --upstream-root "<HOME>" \
  --out-json "$ACUTE_EVAL"

"${PY_RUN[@]}" - <<'PY' "$STAGEA_ROOT/strict_summary_ptd_v2.json" "$STAGEA_EVAL" "$ACUTE_ROOT/texturesam2_acute_learned_rescue/summary.json" "$ACUTE_EVAL" "$SUMMARY_JSON"
import json
import sys
from pathlib import Path

stagea_path = Path(sys.argv[1])
stagea_eval_path = Path(sys.argv[2])
acute_path = Path(sys.argv[3])
acute_eval_path = Path(sys.argv[4])
out_path = Path(sys.argv[5])

stagea = json.loads(stagea_path.read_text())
stagea_eval = json.loads(stagea_eval_path.read_text())
acute = json.loads(acute_path.read_text())
acute_eval = json.loads(acute_eval_path.read_text())

summary = {
    "stageA_partition": {
        "internal": stagea["strict_ptd_learned"],
        "official_noagg": stagea_eval["noagg_official"],
        "agg_generic": stagea_eval["agg_generic"],
    },
    "acute_release": {
        "internal": acute["metrics"],
        "official_noagg": acute_eval["noagg_official"],
        "agg_generic": acute_eval["agg_generic"],
        "switching": acute["switching"],
    },
}
out_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
print(json.dumps(summary, indent=2, sort_keys=True))
PY

log "release transfer completed"
log "summary=$SUMMARY_JSON"
