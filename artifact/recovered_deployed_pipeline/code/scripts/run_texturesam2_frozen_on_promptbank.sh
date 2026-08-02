#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <promptstyle_root> <out_base> [raw_official_masks_dir]" >&2
  exit 1
fi

ROOT=<HOME>
UP=<HOME>
RWTD_ROOT=$ROOT/data/rwtd_kaust256_clean
PROMPTSTYLE=$1
OUT_BASE=$2
RAW_OFFICIAL_MASKS=${3:-}
EMPTY_BASELINE=$OUT_BASE/empty_baseline
V4_ROOT=$OUT_BASE/v4
V6_ROOT=$OUT_BASE/v6
V7_ROOT=$OUT_BASE/v7
V8_ROOT=$OUT_BASE/v8
V9_ROOT=$OUT_BASE/v9
ACUTE_ROOT=$OUT_BASE/acute
OFFICIAL_EXPORT=$OUT_BASE/acute_official_export
OFFICIAL_JSON=$OUT_BASE/acute_official_eval.json

mkdir -p "$OUT_BASE" "$EMPTY_BASELINE"

<HOME> $ROOT/scripts/run_strict_ptd_v4_set_selector.py \
  --rwtd-root $RWTD_ROOT \
  --prompt-masks-root $PROMPTSTYLE \
  --baseline-masks-root $EMPTY_BASELINE \
  --out-root $V4_ROOT \
  --ptd-v3-bundle $ROOT/artifacts/ptd_v3_graph_bundle_sanitized.pkl \
  --ptd-v4-bundle $ROOT/artifacts/ptd_v4_set_bundle_sanitized.pkl

<HOME> $ROOT/scripts/run_strict_ptd_v6_coverage.py \
  --rwtd-root $RWTD_ROOT \
  --prompt-masks-root $PROMPTSTYLE \
  --baseline-masks-root $EMPTY_BASELINE \
  --out-root $V6_ROOT \
  --ptd-v3-bundle $ROOT/artifacts/ptd_v3_graph_bundle_sanitized.pkl \
  --ptd-v6-bundle $ROOT/artifacts/ptd_v6_coverage_bundle_sanitized.pkl

<HOME> $ROOT/scripts/run_strict_ptd_v7_dualgate.py \
  --rwtd-root $RWTD_ROOT \
  --prompt-masks-root $PROMPTSTYLE \
  --v4-masks-root $V4_ROOT/strict_ptd_v4_set/masks \
  --v6-masks-root $V6_ROOT/strict_ptd_v6_coverage/masks \
  --out-root $V7_ROOT

<HOME> $ROOT/scripts/run_strict_ptd_v8_partition.py \
  --rwtd-root $RWTD_ROOT \
  --prompt-masks-root $PROMPTSTYLE \
  --baseline-masks-root $EMPTY_BASELINE \
  --out-root $V8_ROOT \
  --ptd-v3-bundle $ROOT/artifacts/ptd_v3_graph_bundle_sanitized.pkl \
  --ptd-v8-bundle $ROOT/artifacts/ptd_v8_partition_bundle_sanitized_cuda.pkl

<HOME> $ROOT/scripts/run_strict_ptd_v9_v7_v8_gate.py \
  --rwtd-root $RWTD_ROOT \
  --prompt-masks-root $PROMPTSTYLE \
  --v7-masks-root $V7_ROOT/strict_ptd_v7_dualgate/masks \
  --v8-masks-root $V8_ROOT/strict_ptd_v8_partition/masks \
  --out-root $V9_ROOT

<HOME> $ROOT/scripts/run_texturesam2_acute_learned_rescue.py \
  --rwtd-root $RWTD_ROOT \
  --dense-prompt-masks-root $PROMPTSTYLE \
  --v9-masks-root $V9_ROOT/strict_ptd_v9_v7_v8_gate/masks \
  --out-root $ACUTE_ROOT \
  --bundle-path $ROOT/artifacts/ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl \
  --bundle-metrics-json $ROOT/artifacts/ptd_acute_rescue_repairmix_s256_safe_logreg_candidate_metrics.json

<HOME> $ROOT/scripts/export_single_masks_as_official.py \
  --src-masks-dir $ACUTE_ROOT/texturesam2_acute_learned_rescue/masks \
  --dst-dir $OFFICIAL_EXPORT \
  --clear-dst

<HOME> $ROOT/scripts/eval_upstream_texture_metrics.py \
  --pred-folder $OFFICIAL_EXPORT \
  --gt-folder $UP/Kaust256/labeles \
  --upstream-root $UP \
  --out-json $OFFICIAL_JSON

if [ -n "$RAW_OFFICIAL_MASKS" ]; then
  <HOME> $ROOT/scripts/eval_upstream_texture_metrics.py \
    --pred-folder $RAW_OFFICIAL_MASKS \
    --gt-folder $UP/Kaust256/labeles \
    --upstream-root $UP \
    --out-json $OUT_BASE/raw_official_eval.json
fi

printf '\nCompleted frozen prompt-bank run.\nOfficial eval: %s\n' "$OFFICIAL_JSON"
