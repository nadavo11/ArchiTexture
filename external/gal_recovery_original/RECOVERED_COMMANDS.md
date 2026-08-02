# Recovered Commands

## Directly Retained Commands

These were recovered verbatim from retained ledgers or wrapper scripts.

1. Proposal-bank oracle analysis  
   Source: `tmp/tmp.I2lmZijn1o/ArchiTexture/results/EXPERIMENT_LEDGER.md`  
   Command:
   ```bash
   python TextureSAM-v2/scripts/build_rwtd_proposal_oracles.py \
     --rwtd-root TextureSAM-v2/data/rwtd_kaust256_clean \
     --prompt-masks-root TextureSAM-v2/reports/strict_ptd_v11_multibank/overnight_multibank_promptstyle_fixed \
     --v9-masks-root TextureSAM-v2/reports/margin_guard_sweep_swin256/margin_0p0/masks \
     --final-masks-root TextureSAM-v2/reports/release_swinb_full256_audit/texturesam2_acute_learned_rescue/masks \
     --audit-cases-root TextureSAM-v2/reports/release_swinb_full256_audit/texturesam2_acute_learned_rescue/diagnostics/audit_cases \
     --baseline-official-root TextureSAM-v2/reports/repro_upstream_eval/official_0p3_masks \
     --upstream-root TextureSAM_upstream_20260303 \
     --out-root TextureSAM-v2/reports/reviewer_oracles_rwtd_full256
   ```

2. Learned Stage-A control on RWTD  
   Source: `tmp/tmp.I2lmZijn1o/ArchiTexture/results/EXPERIMENT_LEDGER.md`  
   Command:
   ```bash
   python TextureSAM-v2/scripts/build_learned_single_selector.py rwtd \
     --rwtd-root TextureSAM-v2/data/rwtd_kaust256_clean \
     --prompt-masks-root TextureSAM-v2/reports/strict_ptd_v11_multibank/overnight_multibank_promptstyle_fixed \
     --baseline-official-root TextureSAM-v2/reports/repro_upstream_eval/official_0p3_masks \
     --upstream-root TextureSAM_upstream_20260303 \
     --out-root TextureSAM-v2/reports/final_round_learned_single_selector_rwtd \
     --ptd-encoder-ckpt TextureSAM-v2/artifacts/ptd_encoder_swinb_pre_ring.pt \
     --ptd-learned-bundle TextureSAM-v2/artifacts/ptd_learned_swinb_pre_ring.pkl
   ```

3. Acute-on-Stage-A template  
   Source: `TextureSAM-v2/scripts/run_texturebench_release_transfer.sh`  
   Evidence class: wrapper template, not the retained release launch line.  
   Key acute stage:
   ```bash
   "${PY_RUN[@]}" "$ROOT/scripts/run_texturesam2_acute_learned_rescue.py" \
     --rwtd-root "$DATA_ROOT" \
     --dense-prompt-masks-root "$PROMPT_ROOT" \
     --v9-masks-root "$STAGEA_ROOT/strict_ptd_learned/masks" \
     --out-root "$ACUTE_ROOT" \
     --ptd-checkpoint "$ACUTE_CKPT" \
     --ptd-v8-bundle "$ACUTE_V8_BUNDLE" \
     --bundle-path "$ACUTE_BUNDLE" \
     --bundle-metrics-json "$ACUTE_BUNDLE_METRICS"
   ```

4. Frozen prompt-bank full chain template  
   Source: `TextureSAM-v2/scripts/run_texturesam2_frozen_on_promptbank.sh`  
   Evidence class: wrapper template for the alternative strict v4/v6/v7/v8/v9 chain.  
   Key acute stage:
   ```bash
   <HOME> $ROOT/scripts/run_texturesam2_acute_learned_rescue.py \
     --rwtd-root $RWTD_ROOT \
     --dense-prompt-masks-root $PROMPT_ROOT \
     --v9-masks-root $V9_ROOT/strict_ptd_v9_v7_v8_gate/masks \
     --out-root $ACUTE_ROOT \
     --bundle-path $ROOT/artifacts/ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl \
     --bundle-metrics-json $ROOT/artifacts/ptd_acute_rescue_repairmix_s256_safe_logreg_candidate_metrics.json
   ```

## Strongly Supported Reconstructed Release Command

No direct shell-history, tmux, IDE, or report-local log preserved the exact original acute release invocation.  
The following command is reconstructed from `release_swinb_full256_audit/texturesam2_acute_learned_rescue/summary.json`, the byte-identical Stage-A core alias, and the retained acute smoke reproductions:

```bash
conda run -n openworldsam python <HOME> \
  --rwtd-root <HOME> \
  --dense-prompt-masks-root <HOME> \
  --v9-masks-root <HOME> \
  --out-root <HOME> \
  --ptd-checkpoint <HOME> \
  --ptd-v8-bundle <HOME> \
  --bundle-path <HOME> \
  --bundle-metrics-json <HOME> \
  --ptd-device cuda
```

Confidence: `STRONGLY SUPPORTED`, not `PROVEN`, because no retained artifact with the literal launch line has been found.
