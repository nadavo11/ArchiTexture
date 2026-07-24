# Dataset-by-Dataset Variant Audit

**Branch:** `rebuttal/algorithm-variant-audit`. Companion machine-readable table:
`DATASET_VARIANT_MATRIX.csv`. Confidence: *verified* / *strongly supported* / *uncertain* /
*unrecoverable*. **These rows are heterogeneous — they must not be flattened into one ranking.**

> **Reconciliation update (see `FINAL_RECONCILIATION.md §2`):** keep/remove is decided by **paper
> membership**, which is a *different axis* from **on-disk artifact availability**. Two consequences:
> (1) **CAID stays (in the paper) but its prediction artifacts are off-disk** → its numbers are
> *reported, not verified* here. (2) **DeTexture is removed (not in the paper) even though its
> artifacts are on disk.** Do not read "kept" as "verified" or "removed" as "unsupported".
> Also: the "Swin-B" / "rescue" columns for RWTD are *release-recorded / verified-logistic-switch*
> respectively — the pair/core **learner class is not verifiable** (`FINAL_RECONCILIATION.md §1`).

---

## Retention decision (paper membership) vs artifact verifiability

| Dataset | Paper membership → decision | Prediction artifact on disk? | Numbers verifiable here? |
|---|---|---|---|
| RWTD | in paper → **KEEP MAIN** | yes (masks + eval JSON) | **yes (verified)** |
| STLD | in paper → **KEEP MAIN** | yes | **yes (verified)** |
| ControlNet | in appendix → **KEEP APPENDIX** | yes | yes (verified) |
| CAID | in appendix → **KEEP APPENDIX** | **no** (proposal + feature artifacts off-disk) | **no — reported only** |
| DeTexture ADE20K | not in paper → **REMOVE** | yes (on disk) | yes on disk, but irrelevant (not cited) |

---

## Summary: which variant generated each dataset's result

| Dataset | Role | Locus | Variant actually run | Rescue? | Evaluator | Comparable to RWTD full? |
|---|---|---|---|---|---|---|
| **RWTD** | **Primary** | proposal | **Full stack** (merge + core + acute rescue), Swin-B | **YES** | official no-agg invariant | — (it *is* the reference) |
| **STLD** | Primary companion | proposal | **Stage-A** (merge + core, single-mask), STLD-parallel encoder | no | direct-foreground | **No** (Stage-A only + different evaluator) |
| **ControlNet** | Supporting (appendix) | proposal | **Stage-A**, PTD encoder | no | partition-invariant | **No** |
| **CAID** | Breadth (appendix) | proposal **and** feature | **Stage-A** (caid_secondary) + **feature-probe** (feature_parity) | no | partition-invariant | **No** |
| **DeTexture ADE20K** | **Legacy — cut from paper** | feature **and** proposal Stage-A | both exist on disk; **neither is in the current manuscript** | no | partition-invariant | **No** |

---

## RWTD — the only full-method row
- Variant: frozen prompt bank → hybrid descriptor → RF pair → RF core → **acute dense rescue**
  (logreg + HistGB gain). Encoder **Swin-B** (hash-verified). (verified)
- Numbers: full-256 **0.4611 / 0.6966**, common-253 **0.4645 / 0.7013** (official no-agg). (verified —
  `official_eval_full256.json`, `official_eval_common253.json`)
- This is the paper's primary evaluation and the *only* row that runs the complete stack.

## STLD — Stage-A, not the full method
- Variant: `descriptor_mode=hybrid_ptd`, `learned_bundle=ptd_learned_split.pkl`,
  `keep_largest_component=true`, **single-mask** output, **no rescue**. Encoder = STLD-parallel PTD
  (`khan_stld_parallel/.../ptd_encoder.pt`), a *different* encoder from RWTD. (verified —
  `eval/strict_ptd_learned/summary.json`; ledger R10)
- Numbers: all-200 **0.6705 / 0.7249**, common-182 **0.7195 / 0.7791**; direct-foreground evaluator.
  (verified)
- **Resolved question:** STLD uses the **Stage-A** stack (merge + component ranking), *not* the RWTD
  rescue stack. The learned-singleton control (0.7196/0.7731) is a *separate* ablation row, not the
  deployed STLD method. (verified — `route_protocol.tex`; `proposal_ablation.tex`)

## ControlNet-stitched bridge — Stage-A, appendix only
- Variant: Stage-A hybrid, single-mask, no rescue. (verified — `stageA_0p3/strict_ptd_learned/summary.json`)
- Numbers: all-1742 direct **0.4993 / 0.6039**, invariant **0.6803 / 0.6039**. (verified —
  `comparison_summary.json`; `controlnet_secondary.tex`)
- **Resolved:** ControlNet rows are **Stage-A proposal results** (not feature-probe). No causal
  bridge-training claim is made. (verified — paper §06:10; appendix)

## CAID — appears TWICE, both appendix
1. **Proposal Stage-A** (`caid_secondary.tex`): all-3104 invariant **0.6677 / 0.5745**. Source dir
   `caid_eval_20260313/.../binary_partition_summary.json` (ledger S02) is **not on disk in this
   checkout** → *strongly supported, not independently verifiable here*.
2. **Feature-probe** (`feature_parity.tex`): CAID-3104 partition-invariant, e.g. SAM2 coarse
   **0.7263 / 0.5673**. From the off-disk site bundle → *strongly supported*.
- **Resolved:** a CAID *proposal* result can be cited as **Stage-A supporting/breadth only**, but its
  source artifact is absent from this checkout; the CAID *feature-probe* result is diagnostic. They
  are different experiments and must not be merged. Both are appendix-only. (verified roles; artifact
  presence uncertain)

## DeTexture ADE20K — exists, but NOT in the paper
- **Feature-probe:** `outputs/bundle_detexture_fc_eval/summary.json` — 56 imgs, mIoU **0.7435** /
  ARI **0.5532**, variant `feature_cluster_..._coarse_only_sam2`. (verified on disk)
- **Proposal Stage-A:** `detexture_ade20k_eval_20260317/full_validation/` has
  `stageA_0p3/strict_ptd_learned/summary.json`, `eval_0p3/two_mask_partition_summary.json`, and a
  `sam2_original_summary.json` baseline. (verified on disk)
- **Resolved:** DeTexture ADE20K has **both** a feature-probe and a Stage-A proposal result on disk,
  but **the current manuscript does not mention DeTexture/ADE20K at all** (grep of `paper/` = 0 hits).
  Treat all DeTexture rows as **legacy/experimental — not paper evidence**. Do not present them as
  ArchiTexture paper results. (verified — `grep -ri detexture paper/` empty)

---

## Which results must NOT share one comparison table
- **Feature-probe rows vs proposal rows** — different locus, different evaluator/splits (RWTD probe is
  227 public images; proposal RWTD is official-256). The paper already isolates these. (verified —
  §03:28, feature_parity caption)
- **RWTD full-method vs STLD/ControlNet/CAID Stage-A** — different stack (rescue vs none), different
  evaluators (invariant vs direct-foreground). Comparable *within* a route block only. (verified —
  `route_protocol.tex`)
- **DeTexture anything** — not in the paper; never mix into paper tables.
- **CAID proposal (caid_secondary) vs CAID feature (feature_parity)** — different experiments; keep
  separate even though both are CAID.

## Unresolved / left explicitly open
- Exact CAID proposal-space source artifact (`caid_eval_20260313`) is **absent on disk** → the
  0.6677/0.5745 numbers are strongly supported by paper+ledger but not verifiable in this checkout.
- STLD-parallel encoder architecture/counts not hash-checked here (checkpoint present per ledger R10,
  not opened in this audit) → *uncertain* on exact arch; role as STLD Stage-A encoder is *verified*.
- The archived feature-parity site-bundle CSVs (SAM2/SAM3 aggregates) are **absent on disk** →
  numbers strongly supported via `feature_parity.tex`, not re-derivable here.
