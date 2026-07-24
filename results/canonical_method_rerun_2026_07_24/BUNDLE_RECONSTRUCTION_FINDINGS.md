# Bundle reconstruction — findings (Phase: "bundles only")

**Branch:** `rebuttal/canonical-method-rerun` · **Date:** 2026-07-24
**GPU:** NVIDIA RTX A5000 · **torch:** 2.7.0+cu126 · **seed:** 1337 · **encoder:** ConvNeXt-tiny (`ptd_convnext_tiny.pt`, the checkpoint the final method loads)

## What was asked
Per the user's decision ("bundles only, no bank"; SAM2.1-hiera-small pinned for later):
regenerate the missing learned model bundles (v3→v4/v6/v8) that the canonical
proposal-space method requires, PTD-only, without the proposal bank.

## What was done
1. Wrote `retrain_bundles.py` calling the PTD-only trainers (`train_ptd_v3/v4/v6/v8`), seed 1337.
2. **Code fix (required):** the released snapshot's `train_ptd_v4_set_models` and
   `train_ptd_v6_coverage_models` were **non-functional** — they call the refactored
   `_compose_synthetic(...)` with the old `image_size=/min_regions=/max_regions=` kwargs
   instead of a `cfg` object. Fixed by passing the `PTDLearnedTrainConfig` the same
   function already builds five lines later. (See branch diff on
   `proposal_space_route/ptd_v4_set.py` and `ptd_v6_coverage.py`.)
   → **Provenance implication:** the original bundles were built with *pre-refactor*
   code; they cannot be reproduced byte-identically from this snapshot.
3. **Data repair (required):** one PTD image (`ribbed/a2s0e7c4t55d1_2.png`) was 0 bytes
   (1 of 4218; not in `ptd.zip`, unrecoverable). Removed its dangling manifest line.
   See `DATA_REPAIR.md`.
4. Ran two reconstructions: `--full` (code-default sample counts) and `--match-original`
   (sample counts **recovered from the surviving metrics JSONs**: v3=900/v4=270/v6=1800/v8=160).

## Key provenance recovery
The original training invocation's sample counts are **not** the code defaults. The
surviving `*_metrics.json` files record `num_samples_generated` = **900/270/1800/160**
for v3/v4/v6/v8. Matching them (not the 2000/1400/1800/2400 defaults) is strictly more
faithful, and demonstrably so (see table).

## Faithfulness verdict (see `faithfulness_table.md`)

| Bundle | Discriminative match | Threshold/decision match | Verdict |
|---|---|---|---|
| **v3** | AUC 0.9975 vs 0.9965; MAE 0.1122 vs 0.1121 | pair_threshold 0.46 vs 0.44 | **Faithful** |
| **v4** | AUC 0.9987 vs 0.9992 | selector 0.30 vs 0.30 (exact) | **Faithful** |
| **v6** | AUC 0.9994 vs 0.9974 (slightly better) | selector 0.65 vs 0.35; tau_area 0.08 vs 0.04 | **Partial** — thresholds diverge |
| **v8** | — | tau_area/tau_cov/sep exact | **Not faithful** — decision surface diverges |

**v8 is the concern.** At the matched count (160), the tuning constants match exactly,
but the learned val difficulty is far apart: reconstructed val IoU **0.9966 vs original
0.8397**, val MAE **0.0018 vs 0.1266**. The reconstructed synthetic task is trivially
separable while the original's was moderately hard. v8 uses its own composer
(`_compose_synthetic_target_union`, which I did **not** modify), so the refactor is not
the cause — the leading hypothesis is **encoder identity**.

## Leading open question: which encoder did the original bundles use?
I used **ConvNeXt-tiny** (what `run_texturesam2_acute_learned_rescue.py` loads). But the
surviving pair-model metrics file is named **`ptd_learned_swinb_pre_ring_metrics.json`**,
and `ptd_encoder_swinb_pre_ring.pt` (Swin-B, 350 MB) is present. The two canonical
entrypoints disagree on the encoder. The v8 val-difficulty gap is consistent with the
original bundles having been trained against **Swin-B**, not ConvNeXt-tiny. This is
unresolved and is the natural next experiment (rerun `--match-original` with the Swin-B
encoder and compare v8).

## What this run does and does NOT establish
- **Does:** the PTD-only training pipeline runs end-to-end and produces working bundles;
  v3/v4 reconstruct faithfully; the original sample counts were recovered.
- **Does NOT:** reproduce the original bundles byte- or behaviour-identically (v6 thresholds,
  v8 decision surface diverge); and **cannot validate any bundle end-to-end** (reproduce
  RWTD 0.4645/0.7013) because that needs the proposal bank, which was deferred.

## Artifacts (`results/canonical_method_rerun_2026_07_24/artifacts/`)
- `ptd_v{3,4,6,8}_*_bundle_matched.pkl` (primary reconstruction) + `_full.pkl` (default-count).
- `*_metrics_{matched,full}.json`, `runtime_{matched,full}.json`, `environment_*.json`.
- `faithfulness_table.md`, `bundle_hashes.txt`.

## Recommendation
Treat these as a **reconstruction for the record**, not certified canonical artifacts.
Before any of them feed a paper number: (1) resolve the encoder question (Swin-B rerun),
and (2) validate end-to-end against RWTD once the proposal bank is available.
