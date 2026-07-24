# Swin-B encoder-generation reconstruction — findings (COMPLETED)

**Branch:** `rebuttal/canonical-method-rerun` · **Date:** 2026-07-24
**GPU:** RTX A5000 · **torch:** 2.7.0 (unchanged) · **timm:** 0.6.13 isolated on the encoder import path only
**Encoder generation:** `swin_base_patch4_window7_224`, 512-D embedding, 224px training resolution, timm 0.6.13
(these properties are inseparable — this is a generation reconstruction, not a single-variable ablation).

## Preflight (strict, no adapters) — PASSED
`artifacts/preflight_swinb.json`: checkpoint SHA256 `b0247179…de3c`; 362/362 backbone keys;
0 missing / 0 unexpected / 0 shape mismatch; `strict=True` load; 512-D output; deterministic on
5 fixed PTD images. No key rewriting, adapters, reshaping, or fallback.

## Setup held fixed
Repaired PTD manifest, train/val split, synthetic generator, trainer compat patches, model classes,
scorer hyperparameters, threshold-selection procedure, seed 1337, matched counts (v3=900/v4=270/v6=1800/v8=160),
torch 2.7, all downstream sklearn/scorer code. Changed only the encoder generation. Runtime 1143 s.

## Three-generation comparison (see `faithfulness_table.md`, `encoder_ablation_faithfulness.csv`)

| Bundle | metric | historical | ConvNeXt | Swin-B |
|---|---|---|---|---|
| v3 | pair_threshold | 0.44 | 0.46 | 0.49 |
| v3 | score MAE | 0.1121 | 0.1122 | 0.1121 |
| v4 | selector | 0.30 | 0.30 | 0.30 |
| v4 | F1 | 0.9889 | **0.9897** | 0.9647 |
| v6 | selector | 0.35 | 0.65 | 0.62 |
| v6 | coverage_tau_area / cov | 0.04 / 0.08 | **0.04 / 0.08** | 0.12 / 0.12 |
| v8 | selector | 0.41 | 0.30 | 0.30 |
| v8 | val IoU | 0.8397 | 0.9966 | **1.0000** |
| v8 | val MAE_reg | 0.1266 | 0.0018 | 0.0015 |

## Answers to the five central questions

1. **Does Swin-B move v8 toward 0.840 IoU / 0.127 MAE?** **No — the opposite.** Swin-B gives
   val IoU **1.0000** / MAE **0.0015**, *even more trivially easy* than ConvNeXt (0.9966 / 0.0018).
   Neither encoder reproduces the historical v8 difficulty.
2. **Does v8 recover its historical selector threshold (0.41)?** **No.** Swin-B gives 0.30 (same as ConvNeXt).
3. **Does v6 move from 0.65 toward 0.35?** **No.** Swin-B gives 0.62 (essentially unchanged), and its
   coverage taus (0.12/0.12) are *further* from historical (0.04/0.08) than ConvNeXt's exact match.
4. **Are v3/v4 still faithful?** v3: yes for both (thresholds 0.44→0.46/0.49; MAE identical). v4:
   ConvNeXt stays faithful (F1 0.990 vs 0.989); **Swin-B degrades** (F1 0.965).
5. **Is one encoder generation consistently closer?** **Yes — ConvNeXt.** It is equal-or-closer to the
   historical metrics on every bundle (v4 F1, v6 taus decisively; v3 comparable; v8 both fail identically).

## Verdict (per the stated interpretation rules)
This matches interpretation rule 3: **Swin-B does not improve fidelity.** Therefore the encoder is
**not** the source of the v6/v8 divergence — swapping to the historical Swin-B generation moves v8
in the wrong direction and leaves v6 unchanged, while degrading v4. The remaining divergence is
attributed to **unrecovered pre-refactor generator / preprocessing / split logic** (v8 uses its own
composer `_compose_synthetic_target_union`, whose historical behavior is not reproduced by either encoder).

**Encoder-identity conclusion:** the historical bundles' encoder cannot be certified from behavior, but
there is **no evidence favoring Swin-B**, and ConvNeXt-tiny is consistently the more faithful reconstruction
encoder. Do **not** claim Swin-B as the canonical encoder. Keep ConvNeXt-tiny as the working reconstruction
encoder; treat the deeper v8/v6 calibration gap as an open, generator-level provenance issue.

## Bundle hashes (kept local)
See `bundle_hashes.txt` (Swin-B rows). Swin-B `.pkl` bundles retained locally, not committed.

## Still not done (unchanged)
No end-to-end validation (needs the proposal bank); no rescue retrain. Encoder/bundle identity
was the gate and is now settled to the extent the artifacts allow.
