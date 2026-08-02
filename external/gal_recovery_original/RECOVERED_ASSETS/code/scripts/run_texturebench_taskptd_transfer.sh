#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 5 ]; then
  echo "usage: $0 <dataset_root> <promptstyle_root> <baseline_masks_root> <pseudo_ptd_root> <out_root>" >&2
  exit 1
fi

ROOT="<HOME>"
CONDA_ENV="${CONDA_ENV:-openworldsam}"
PY_RUN=(conda run -n "$CONDA_ENV" python)

DATA_ROOT="$1"
PROMPT_ROOT="$2"
BASELINE_ROOT="$3"
PSEUDO_PTD_ROOT="$4"
OUT_ROOT="$5"

PTD_EPOCHS="${PTD_EPOCHS:-3}"
PTD_BATCH_SIZE="${PTD_BATCH_SIZE:-32}"
PTD_IMAGE_SIZE="${PTD_IMAGE_SIZE:-192}"
PTD_MAX_TRAIN_IMAGES="${PTD_MAX_TRAIN_IMAGES:-120000}"
PTD_BACKBONE="${PTD_BACKBONE:-convnext_small}"
PTD_EMB_DIM="${PTD_EMB_DIM:-512}"
PTD_SYNTH_V2="${PTD_SYNTH_V2:-1600}"
PTD_SYNTH_V3="${PTD_SYNTH_V3:-2400}"
PTD_SYNTH_V8="${PTD_SYNTH_V8:-800}"
PTD_SYNTH_ACUTE="${PTD_SYNTH_ACUTE:-512}"
PTD_SYNTH_IMAGE_SIZE="${PTD_SYNTH_IMAGE_SIZE:-256}"
SEED="${SEED:-1337}"

MODEL_ROOT="$OUT_ROOT/models"
STAGEA_ROOT="$OUT_ROOT/stageA_taskptd"
V8_ROOT="$OUT_ROOT/v8_taskptd"
ACUTE_ROOT="$OUT_ROOT/acute_taskptd"
STAGEA_EXPORT="$OUT_ROOT/stageA_taskptd_official"
ACUTE_EXPORT="$OUT_ROOT/acute_taskptd_official"
STAGEA_EVAL="$OUT_ROOT/stageA_taskptd_eval.json"
ACUTE_EVAL="$OUT_ROOT/acute_taskptd_eval.json"
SUMMARY_JSON="$OUT_ROOT/taskptd_transfer_summary.json"

PTD_CKPT="$MODEL_ROOT/ptd_encoder.pt"
PTD_V2_BUNDLE="$MODEL_ROOT/ptd_learned_bundle.pkl"
PTD_V2_METRICS="$MODEL_ROOT/ptd_learned_metrics.json"
PTD_V3_BUNDLE="$MODEL_ROOT/ptd_v3_graph_bundle.pkl"
PTD_V3_METRICS="$MODEL_ROOT/ptd_v3_graph_metrics.json"
PTD_V8_BUNDLE="$MODEL_ROOT/ptd_v8_partition_bundle.pkl"
PTD_V8_METRICS="$MODEL_ROOT/ptd_v8_partition_metrics.json"
ACUTE_BUNDLE="$MODEL_ROOT/ptd_acute_bundle.pkl"
ACUTE_METRICS="$MODEL_ROOT/ptd_acute_metrics.json"

mkdir -p "$OUT_ROOT" "$MODEL_ROOT"

ts() { date +"%Y-%m-%d %H:%M:%S"; }
log() { echo "[$(ts)] $*"; }

log "task-specific PTD transfer start"
log "dataset_root=$DATA_ROOT"
log "pseudo_ptd_root=$PSEUDO_PTD_ROOT"

"${PY_RUN[@]}" "$ROOT/scripts/run_strict_ptd_v2.py" \
  --rwtd-root "$DATA_ROOT" \
  --prompt-masks-root "$PROMPT_ROOT" \
  --baseline-masks-root "$BASELINE_ROOT" \
  --out-root "$STAGEA_ROOT" \
  --ptd-root "$PSEUDO_PTD_ROOT" \
  --ptd-encoder-ckpt "$PTD_CKPT" \
  --ptd-learned-bundle "$PTD_V2_BUNDLE" \
  --ptd-learned-metrics-json "$PTD_V2_METRICS" \
  --train-if-missing \
  --ptd-epochs "$PTD_EPOCHS" \
  --ptd-batch-size "$PTD_BATCH_SIZE" \
  --ptd-image-size "$PTD_IMAGE_SIZE" \
  --ptd-max-train-images "$PTD_MAX_TRAIN_IMAGES" \
  --ptd-backbone "$PTD_BACKBONE" \
  --ptd-emb-dim "$PTD_EMB_DIM" \
  --synthetic-samples "$PTD_SYNTH_V2" \
  --synthetic-image-size "$PTD_SYNTH_IMAGE_SIZE" \
  --seed "$SEED"

"${PY_RUN[@]}" "$ROOT/scripts/run_strict_ptd_v8_partition.py" \
  --rwtd-root "$DATA_ROOT" \
  --prompt-masks-root "$PROMPT_ROOT" \
  --baseline-masks-root "$BASELINE_ROOT" \
  --out-root "$V8_ROOT" \
  --ptd-root "$PSEUDO_PTD_ROOT" \
  --ptd-encoder-ckpt "$PTD_CKPT" \
  --ptd-v3-bundle "$PTD_V3_BUNDLE" \
  --ptd-v3-metrics-json "$PTD_V3_METRICS" \
  --ptd-v8-bundle "$PTD_V8_BUNDLE" \
  --ptd-v8-metrics-json "$PTD_V8_METRICS" \
  --train-if-missing \
  --ptd-epochs "$PTD_EPOCHS" \
  --ptd-batch-size "$PTD_BATCH_SIZE" \
  --ptd-image-size "$PTD_IMAGE_SIZE" \
  --ptd-max-train-images "$PTD_MAX_TRAIN_IMAGES" \
  --synthetic-samples-v3 "$PTD_SYNTH_V3" \
  --synthetic-samples-v8 "$PTD_SYNTH_V8" \
  --synthetic-image-size "$PTD_SYNTH_IMAGE_SIZE" \
  --seed "$SEED"

"${PY_RUN[@]}" "$ROOT/scripts/run_texturesam2_acute_learned_rescue.py" \
  --rwtd-root "$DATA_ROOT" \
  --dense-prompt-masks-root "$PROMPT_ROOT" \
  --v9-masks-root "$STAGEA_ROOT/strict_ptd_learned/masks" \
  --out-root "$ACUTE_ROOT" \
  --ptd-root "$PSEUDO_PTD_ROOT" \
  --ptd-checkpoint "$PTD_CKPT" \
  --ptd-v8-bundle "$PTD_V8_BUNDLE" \
  --bundle-path "$ACUTE_BUNDLE" \
  --bundle-metrics-json "$ACUTE_METRICS" \
  --train-if-missing \
  --retrain \
  --core-surrogate v8 \
  --synthetic-samples "$PTD_SYNTH_ACUTE" \
  --synthetic-image-size "$PTD_SYNTH_IMAGE_SIZE" \
  --seed "$SEED" \
  --cls-model logreg_balanced \
  --decision-architecture candidate_cls \
  --train-core-mode repair_mix \
  --repair-core-prob 0.85 \
  --label-mode oracle_safe_winner \
  --supervision-source gt \
  --gain-positive-margin 0.03 \
  --safe-min-ari-gain 0.0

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

"${PY_RUN[@]}" - <<'PY' "$STAGEA_ROOT/strict_summary_ptd_v2.json" "$STAGEA_EVAL" "$V8_ROOT/strict_summary_ptd_v8_partition.json" "$ACUTE_ROOT/texturesam2_acute_learned_rescue/summary.json" "$ACUTE_EVAL" "$SUMMARY_JSON"
import json
import sys
from pathlib import Path

stagea_path = Path(sys.argv[1])
stagea_eval_path = Path(sys.argv[2])
v8_path = Path(sys.argv[3])
acute_path = Path(sys.argv[4])
acute_eval_path = Path(sys.argv[5])
out_path = Path(sys.argv[6])

stagea = json.loads(stagea_path.read_text())
stagea_eval = json.loads(stagea_eval_path.read_text())
v8 = json.loads(v8_path.read_text())
acute = json.loads(acute_path.read_text())
acute_eval = json.loads(acute_eval_path.read_text())

summary = {
    "stageA_taskptd": {
        "internal": stagea["strict_ptd_learned"],
        "official_noagg": stagea_eval["noagg_official"],
        "agg_generic": stagea_eval["agg_generic"],
        "training": stagea["training"],
    },
    "v8_taskptd": {
        "internal": v8["strict_ptd_v8_partition"],
        "training": v8["training"],
    },
    "acute_taskptd": {
        "internal": acute["metrics"],
        "official_noagg": acute_eval["noagg_official"],
        "agg_generic": acute_eval["agg_generic"],
        "switching": acute["switching"],
        "training": acute["training"],
    },
}
out_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
print(json.dumps(summary, indent=2, sort_keys=True))
PY

log "task-specific PTD transfer completed"
log "summary=$SUMMARY_JSON"
