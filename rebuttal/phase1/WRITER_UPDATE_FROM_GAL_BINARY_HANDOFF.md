# WRITER UPDATE — from Gal binary handoff

What changed for the manuscript after the exact deployed binaries were recovered and reproduced.
**Do not broadly rewrite prose.** Apply the specific edits below.

## Statements now STRONGER (supported by exact recovered binaries + reproduction)
- Exact deployed inference is **independently reproduced byte-identically** from released checkpoints
  (smoke 10/10; full-256 in `GAL_EXACT_INFERENCE_REPRODUCTION_REPORT.md`).
- Exact learned bundles recovered (v3/v4/v6/v8/rescue + Stage-A) — all hash-verified.
- Exact deployed proposal bank recovered (9,740 masks, digest `bbee5007`).
- Repair/rescue architecture verified: frozen core + `candidate_cls` safe-switch + HGBR gain, 21/256 images switched.
- Full pipeline independently runnable via `reproduce_deployed_rwtd.py`.

## Statements still LIMITED (keep honest)
- **Training** recipe is complete but the exact scene/pair **manifests + seed are missing** →
  end-to-end retraining not verified (T3). Frame as "released-checkpoint inference reproduces; training
  data instance not fully recovered."
- Literal deployed launch line + release-local env provenance unproven (STRONGLY SUPPORTED).

## Numbers UNCHANGED (reproduced/confirmed exactly — do not edit)
- Deployed RWTD partition-invariant `acute_miou = 0.7642`, `acute_ari = 0.6804`.
- Core `v9_miou = 0.7458`, `v9_ari = 0.6592`; Δ from rescue = +0.0184 mIoU on 21 images.
- Official no-agg IoU: **0.4611** full-256, **0.4645** common-253.
- Bank: 256 imgs / 9,740 masks / mean 38.05.

## Numbers requiring CORRECTION
- **None from the deployed side.** The deployed numbers are confirmed.
- Internally: retract SF-10's "learner not reproducible" and the Path-B 0.54–0.65 framing as bearing on
  the deployed method (different, reconstructed pipeline). See discrepancy report.

## Specific manuscript sentence guidance
1. Reproducibility statement —
   - current (if present): learned proposal method has a reproducibility limitation.
   - replacement: "The deployed proposal pipeline is reproducible from released checkpoints: exact
     encoder, learned bundles, and dense proposal bank regenerate the reported RWTD predictions
     byte-identically. Training uses PTD-only synthetic supervision; the exact training-scene manifests
     were not archived, so end-to-end retraining is not independently verified."
   - evidence: `GAL_EXACT_INFERENCE_REPRODUCTION_REPORT.md`, `GAL_TRAINING_REPRODUCIBILITY_REPORT.md`.
2. Evaluator wording — ensure each table states its family; headline RWTD proposal number is family-A
   partition-invariant 0.7642 (evidence: `FINAL_EVALUATOR_PARITY_REPORT.md`).
3. `v9` naming — where the paper/appendix says "v9", clarify it denotes the Stage-A core mask root (not
   the strict-v9 gate). Evidence: `GAL_DEPLOYED_PIPELINE_GRAPH.md`.
