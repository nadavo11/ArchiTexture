# GAL DEPLOYED PIPELINE GRAPH (from executable assets)

Derived from the recovered runner `code/run_texturesam2_acute_learned_rescue.py` + `texturesam_v2/*`
and the traced example `intermediates/trace_448/`. This supersedes any earlier inferred graph.

## Runtime path (deployed RWTD acute release)
```
RWTD image  (rwtd_kaust256_clean/images/<id>.jpg)
  │
  ├─ frozen dense proposal bank  (proposal_bank/payload/rwtd_<id>_p*_m*.png; ~38/img)   [PROVEN bbee5007]
  │     loader: PromptMaskProposalStore(ProposalLoadConfig(min_area=24))
  │
  ├─ v9 core  (PRE-COMPUTED, supplied as --v9-masks-root = v9_masks/masks/<id>.png)     [PROVEN 35f9975d]
  │     ≡ margin_guard_sweep_swin256/margin_0p0 ≡ Stage-A swinb_pre_ring core (mean 3.84 components)
  │
  ├─ descriptors: compute_texture_feature_map + region_descriptor (60-D handcrafted)
  │               + PTDTextureEncoder(swinb) region emb (512) + ring-context (512) = 1084-D
  │
  ├─ rescue candidates R_k: dense-bank consensus/union masks around the core
  │     (v9stack core surrogate uses v4+v6+v8 scorers over the bank)
  │
  ├─ per (core C*, R_k) feature vector  (107-D)  → two deployed learners:
  │     • cls_estimator  LogisticRegression(logreg_balanced)  → pred_prob   (safe-switch)
  │     • reg_model      HistGradientBoostingRegressor        → pred_gain
  │     adjusted_gain = pred_gain (+ ari_gain_weight 0.25 · Δari term);  gain_positive_margin 0.03
  │
  └─ decision (decision_architecture = candidate_cls):
        keep C* UNLESS some R_k has pred_prob positive → then pick positive candidate with
        highest rank_adjusted_gain (see trace_448: candidate_ranking_order, is_selected).
        → final mask/<id>.png
  │
  └─ evaluator: metrics.rwtd_invariant_metrics (partition-invariant, family A)  +  official no-agg export (family B)
```

## v3 / v4 / v6 / v8 / v9 / rescue — the actual relationship
- **v3** = pairwise-compatibility (merge) classifier + component score regressor (10-D each). It is the
  grouping primitive; **v4, v6, v8 each internally load the v3 bundle** (`v3_bundle_path`) and build on it.
- **v4** (16-D), **v6** (20-D, coverage-aware), **v8** (26-D, partition, sep_tau 0.30) are **the
  "v9stack" core-surrogate ensemble** used to score/derive candidates — they are *alternatives/stages*
  composing the core-surrogate, **not** a strictly sequential v3→v4→…→v8 chain applied to the final image.
- **v9** is **not a model** — it is the **name of the precomputed core mask root** (`margin_0p0`), which
  is byte-identical to the Stage-A Swin-B core. Supplied to the runner as `--v9-masks-root`.
- **rescue** = the acute layer (safe-switch logreg + gain HGBR) that runs on top of the v9 core using
  dense-bank candidates. Only this layer changes the output, on **21/256** images.

## Answers to the required questions
- **Sequential or alternatives?** The final deployed run is: precomputed v9 core → v9stack (v4/v6/v8 over
  v3) produces candidate scoring → acute rescue decides keep/switch. v4/v6/v8 are ensemble members of the
  core-surrogate, not a linear pipeline on the image.
- **Does v4 choose among v3 candidates or raw proposals?** Among **v3-derived** candidate components
  (v4 loads the v3 bundle), not raw proposals.
- **What creates `v9-masks-root`?** The Stage-A Swin-B core run (aliased `margin_guard_sweep_swin256/margin_0p0`);
  supplied precomputed. (Gal open Q2: the alias copy step itself.)
- **What triggers repair?** A dense candidate `R_k` with `cls_estimator` positive (`pred_prob` past the
  balanced logreg decision), subject to `gain_positive_margin 0.03` / `safe_min_ari_gain 0.0`.
- **What does the gain regressor rank?** Candidate `(C*,R_k)` pairs by predicted IoU gain →
  `adjusted_gain`; the highest-ranked positive candidate is selected (`rank_adjusted_gain==1`, `is_selected`).
- **If no safe repair exists?** Core `C*` is kept unchanged (235/256 images; `final_source` ∈ {v9_keep, margin_keep_core}).

## Verification anchor
`trace_448/audit_case/audit_manifest.json` records the full candidate table (pred_prob, pred_gain,
adjusted_gain, ranking, is_selected) for image 448 — reproduced byte-identically in our smoke (below).
