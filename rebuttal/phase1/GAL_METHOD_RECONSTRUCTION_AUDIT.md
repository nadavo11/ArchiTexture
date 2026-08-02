# GAL — METHOD RECONSTRUCTION AUDIT

Question this answers (the decisive one): **does Gal's recovered code contain a *different and
complete* training recipe from the one we already tried (the synthetic-PTD / Voronoi-fragment
recipe)?**

## Answer: **NO.**
Gal's recovered training code is the **same synthetic-PTD composition family** we already used in
Path B. There is **no hidden real-proposal supervision, no curated-multibank training, no
hard-negative mining from real data, no different source.** Evidence:

- All strict v3/v4/v6/v8 training scripts label the source verbatim: *"PTD-derived synthetic masks
  only (v3/v4)"*, *"PTD-derived synthetic multi-region texture unions only (v8)"*
  (`run_strict_ptd_v{4,6,8}_*.py:202-203`).
- The acute `_train_bundle` (`run_texturesam2_acute_learned_rescue.py:1642+`) trains on
  `PTDImageBackend(ptd_root)` → `_compose_synthetic_target_union` → `_make_synthetic_proposals_union`,
  with oracle labels over synthetic GT and **synthetically generated** wrong-side negatives
  (`_coherent_wrong_side_candidates`). Same compositor family as `texturesam_v2.ptd_v8_partition` /
  `ptd_v4_set` that Path B exercised.
- The **dense multibank is inference-only**: it is loaded via
  `PromptMaskProposalStore(ProposalLoadConfig(...))` from `--dense-prompt-masks-root` to generate
  rescue candidates at inference (`run_strict_ptd_v11_dense_rescue.py:179`,
  acute runner `--dense-prompt-masks-root`). It is **never** a training input.

**Consequence:** the learned behavior is *underdetermined from code alone*, and the recipe on hand is
the same one that already failed to reproduce the deployed instance (Path B grouping/selector 0.54–0.65).
Any bundle we train now is a **new reconstruction**, not the deployed method — and it could not even be
made bit-deterministic, because the exact synthetic scene/pair manifests **and training seed are
`NEVER FOUND`**. Why the deployed run nonetheless reaches 0.7642 is not a secret training source: it is
the specific *fitted* Stage-A bundle applied over the specific *deployed multibank*, plus the acute
layer — i.e. it lives in the **missing binaries (B1–B6)**, not in an unrecovered recipe.

## Per-component classification
Logic = stage algorithm present in recovered scripts + local `texturesam_v2`. Learned-state = whether
a fitted bundle is needed for deployed behavior. Recipe = training procedure recovered (source, labels,
counts, hyperparams). Rebuildable-now = can we produce a *runnable* stage today (code) — with a
separate note on whether the *exact deployed* stage is reproducible without the missing binary.

| Component | Logic recovered? | Learned state required? | Training recipe recovered? | Rebuildable now? |
|---|---|---|---|---|
| Proposal filtering/ordering | **Yes** (`proposals.py`, `ProposalLoadConfig` min_area/order) | No | N/A | **Yes** |
| Feature extraction | **Yes** (`features.compute_texture_feature_map`, `region_descriptor`; `ptd_encoder`) | Encoder weights — **HAVE** (`b0247179` hash-match) | encoder-train not in pkg (weights recovered) | **Yes** |
| Pair compatibility | **Yes** (`ptd_v3`) | **Yes** — in Stage-A bundle **B1 (missing)** | Yes (synthetic-PTD, same family) | code Yes · exact needs **B1** |
| Group construction | **Yes** (`ptd_v3` graph grouping) | Partial (driven by pair model) | N/A | code Yes · exact needs **B1** |
| Candidate ranker (component score) | **Yes** | **Yes** — in Stage-A bundle **B1 (missing)** | Yes (same family) | code Yes · exact needs **B1** |
| Selector (v4) | **Yes** (`ptd_v4_set.PTDV4SetScorer`) | **Yes** — **B3 (missing)** | Yes (thr 0.30, synthetic) | code Yes · exact needs **B3** |
| v6 / v8 stages | **Yes** (`ptd_v6_coverage`, `ptd_v8_partition`) | **Yes** — **B4/B5 (missing)** | Yes (thr 0.35/0.41, synthetic) | code Yes · exact needs **B4/B5** |
| Rescue candidate generator | **Yes** (acute script `_coherent_wrong_side_candidates`; dense-bank consumption) | No separate weights (uses encoder + bank) | Yes (repair_mix synthetic) | code Yes · needs bank **B6** at inference |
| Safe-switch (candidate_cls) | **Yes** (acute script) | **Yes** — logreg in acute bundle **B2 (missing)** | Yes (oracle_safe_winner) | code Yes · exact needs **B2** |
| Gain model (HistGBR) | **Yes** (acute script) | **Yes** — in acute bundle **B2 (missing)** | Yes (ari_gain_weight 0.25) | code Yes · exact needs **B2** |
| Evaluator + output | **Yes** (`metrics.rwtd_invariant_metrics` + official import) | No | N/A | **Yes** |

## What "rebuild" means here
1. **Rebuild the inference code — YES (feasible now).** Every stage exists in recovered scripts + local
   `texturesam_v2`; we can package a clean, path-sanitized reimplementation. It will not run
   *meaningfully* until the learned bundles (B1–B5) + bank (B6) arrive — code without coefficients
   produces no deployed behavior.
2. **Retrain the same architecture — POSSIBLE but non-identical.** The recipe is fully specified, but it
   is the **same synthetic-PTD recipe already shown not to transfer** to the deployed numbers, and the
   exact scene/pair manifests + seed are missing → result would be a **new reconstruction that must earn
   its own paper numbers**, not the deployed method. **Per standing instruction: do not retrain.**
3. **Reproduce the exact deployed result — NO from code+metrics alone.** Requires the original bundles +
   deployed bank (B1–B6). With those, the core reproduces **without any retraining** (frozen encoder +
   fitted Stage-A bundle over the deployed multibank), then the acute layer adds the +21-image rescue.

## Bottom line
The map is complete; the method's *implementation* is rebuildable; the deployed *instance* is not,
because its learned coefficients + the deployed bank are exactly the withheld binaries. The correct
next action is **binary handover (B1–B6)**, not a retrain. See
`GAL_BINARY_REQUEST_MANIFEST.md`. This confirms and does not soften the frozen SF-10 correction in
`GAL_RECOVERY_SCIENTIFIC_DISCREPANCIES.md`.
