# Canonical-Method Rerun — Phase 1–3 Findings and STOP verdict

**Branch:** `rebuttal/canonical-method-rerun`
**Date:** 2026-07-24
**Checkout:** `/home/nada/PycharmProjects/ArchiTexture`
**GPU:** 1 CUDA device available (torch reports cuda=True).

## Executive verdict

**The canonical ArchiTexture proposal-space method cannot be run in this
checkout, on any of the five datasets.** The exercise is blocked at Phase 1
(define canonical method) and Phase 3 (verify proposal banks). Per the task's
explicit rule — *"If the exact RWTD checkpoint bundle cannot be recovered, stop
and report the missing component. Do not silently substitute another model"* —
I stopped rather than fabricate a rerun. Phases 4–8 were not attempted.

I did complete the auditable parts that were possible, and they also **prove the
methodological inconsistency the task set out to fix**.

## What is recoverable (Phase 1)

Present and usable:
- **Texture encoder** `ptd_encoder_swinb_pre_ring.pt`
  (sha256 `b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c`, 350 MB), Swin-Base "pre_ring".
- Alt encoder `ptd_convnext_tiny.pt` (sha256 `114176f3...175f7`), `dtd_small_cnn.pt`.
- Full pipeline **source code** (`proposal_space_route/` package + run scripts).
- Some **thresholds** from metrics JSONs: pair_threshold `0.44`, v6 selector_threshold `0.41`,
  coverage_tau_area `0.03`, coverage_tau_cov `0.08`, separation_tau `0.30`.

See `canonical_method.yaml` for the full recovered/missing breakdown.

## Load-bearing missing components (Phase 3 blockers)

Searched the entire repo (excluding `.venv`). **Zero copies found** of:

| Component | Role | Expected path |
|---|---|---|
| `ptd_v4_set_bundle_sanitized.pkl` | set scorer | `artifacts/` |
| `ptd_v6_coverage_bundle_sanitized.pkl` | coverage scorer | `artifacts/` |
| `ptd_v8_partition_bundle_sanitized_cuda.pkl` | **core/partition scorer** | `artifacts/` |
| `ptd_acute_rescue_bundle.pkl` | **rescue classifier + gain regressor** | `artifacts/` |
| proposal bank (`overnight_multibank_promptstyle_fixed`) | frozen SAM proposals | dir exists, **0 files** |
| v9 core masks (`margin_0p0/masks`) | core selection input | **absent** |
| SAM proposal-generator checkpoint | to regenerate the bank | **absent** |

Without the v8-partition and acute-rescue bundles, the core/partition scorer and
rescue model **cannot be instantiated**. Without the proposal bank and v9 core
masks (and no SAM checkpoint to regenerate them), the pipeline has **no inputs**.
This is the anonymized submission snapshot; these artifacts were evidently
sanitized/stripped from it. Only final output masks + eval CSVs survive.

## The inconsistency is confirmed from artifacts (Phase 2)

The manuscript's claim of one method across datasets is **not supported by the
retained artifacts**:

- **RWTD** final masks came from `run_texturesam2_acute_learned_rescue.py`
  (the full merge/core/rescue stack). mIoU/ARI ≈ **0.4645 / 0.7013** (common-253).
- **STLD** exported result is a **learned single-selector** variant, not the full stack.
- **DeTexture-ADE20K** (`outputs/bundle_detexture_fc_eval/summary.json`) is explicitly
  *"feature_cluster_coarse_to_fine_global_pooled ... sam2"* → **Stage-A feature route**,
  mIoU/ARI = **0.7435 / 0.5532** (56 images).
- **ControlNet-stitched** (`outputs/bundle_controlnet_fc_eval/summary.json`) is a
  *"Vanilla pooled coarsest CFC head on a frozen SAM-2 coarsest image embedding"*
  → **Stage-A feature route**.
- **CAID** exists only as a feature-route fixture; **raw CAID data is not in the checkout**.

So: **RWTD = full proposal-consolidation method; DeTexture/ControlNet/CAID = Stage-A
feature-cluster head; STLD = a selector variant.** These are different methods,
exactly as the manuscript admits. See `existing_results_provenance.csv` and
`dataset_compatibility_audit.csv`.

## Answers to the Phase 8 questions (as far as evidence allows)

1. **What is the canonical method?** The RWTD full stack: frozen SAM proposal bank
   → Swin-B pre_ring encoder + handcrafted descriptor → learned pair-compatibility
   (thr 0.44) → graph/candidate construction → v4/v6/v8 core-partition scorer
   (selector 0.41) → acute learned rescue → thresholded final mask. Only partially
   specifiable here because the learned bundles are missing.
2. **Did the same method run on all five datasets?** **No — it cannot even be run
   here on one.** And historically it was only ever applied to RWTD (STLD used a
   selector variant; the other three used the Stage-A feature route).
3. **Which rows used a different generation?** DeTexture, ControlNet, CAID (Stage-A
   feature route); STLD (selector variant). Confirmed from artifacts.
4. **Corrected canonical results?** Not obtainable in this checkout — blocked.
5. **Does "same method across datasets" survive?** **No, on current evidence.**
6. **Narrower supportable claim?** ArchiTexture (the full proposal-consolidation
   method) is demonstrated on **RWTD**. The frozen-SAM **feature-cluster probe** is
   what generalizes across DeTexture/ControlNet/CAID/STLD and should be presented as
   a *diagnostic probe*, not the same deployed method.
7. **What must change?** Any table/caption/'claim implying one method spans all five
   datasets. Relabel DeTexture/ControlNet/CAID rows as Stage-A feature-probe
   diagnostics; relabel STLD as selector variant; keep RWTD as the canonical method row.
8. **Unsafe to mention until rerun:** any unified cross-dataset ArchiTexture headline;
   any DeTexture/ControlNet/CAID number presented as the full method.

## Recommendation

To actually execute Phases 4–8, provide the **non-sanitized working artifacts**:
the four `*_bundle*.pkl` model files, the populated proposal bank, the v9 core
masks, and the SAM proposal-generator checkpoint — plus raw CAID data. They are
not in this repository. Point me at the machine/branch/archive that holds them
(the oracle CSVs here were generated 2026-05-03, so that environment had them),
and I will run the canonical method unchanged across all datasets.

Until then, the honest, paper-safe position is item 6 above.
