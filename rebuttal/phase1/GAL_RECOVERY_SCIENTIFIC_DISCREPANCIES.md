# GAL RECOVERY — SCIENTIFIC DISCREPANCIES

Per campaign Outcome-4: where recovered evidence differs from prior understanding, **freeze the
affected conclusion, do not silently rewrite history, and determine whether the original result
remains valid.** The recovered package does **not** contradict the manuscript. It **does** contradict
this project's own earlier interim conclusion (SF-10 / Path-B). That conclusion must be frozen.

## D-1 (CRITICAL) — SF-10 "learned method not reproducible" is a FALSE NEGATIVE
**Prior claim (commits `e57d97ec`…`8a3f2a12`, `SCIENTIFIC_FLAGS.md` SF-10):** from-scratch learners
scored 0.54–0.65 partition-invariant mIoU, "below trivial baseline 0.841 and deployed 0.764" ⇒ the
deployed learned proposal method "does not reproduce."

**Recovered evidence contradicts the *framing*, not the manuscript:**
1. The deployed RWTD 0.7642 is **not** produced by a from-scratch grouping learner. It is the
   **frozen Stage-A Swin-B core (0.7458)** plus a **21-image acute rescue (+0.0184)**. 235/256 final
   masks equal the frozen core (`proposal_counts_by_stage.csv`; `DEPLOYED_PIPELINE_REPORT.md`).
2. Path-B rebuilt the **wrong pipeline** relative to the deployment:
   - grouping/selector-only, **no acute rescue layer**;
   - wrong sample budgets: Path-B used 900 (v3) / 1400 (v4) / 3500 (scale-up); deployment uses
     **480** (Stage-A) / **256** (acute rescue) — as the manuscript states and the metrics JSONs confirm;
   - a **rebuilt** SAM2 bank, not the deployed dense multibank (digest `bbee5007…`);
   - it never had the deployed encoder/bundle weights.
3. The manuscript's description (frozen bank; learned pair+component core; RWTD-only `candidate_cls`
   dense-rescue; 480/256 PTD-only samples; `oracle_safe_winner`) **matches Gal's recovered bundles
   verbatim**. The paper is internally consistent with the recovered deployment.

**Action:** SF-10's "not reproducible" conclusion is **FROZEN / RETRACTED as a false negative.** The
correct statement: *the deployed method is exactly as described and is reproducible from the deployed
checkpoints (Gal-attested byte-identical smoke reruns); our earlier from-scratch attempt reproduced a
different, reconfigured pipeline and therefore cannot bear on the deployed method's reproducibility.*
Do not carry SF-10's implication into the paper. Do not, however, upgrade to an unqualified
"reproduced" until the withheld binaries are shipped and we independently replay (Gate A).

## D-2 — "v9" is an alias for the Stage-A core, not a strict-v9 result
The release audit summary labels `margin_guard_sweep_swin256/margin_0p0` as `v9_masks_root`, but it
is **byte-identical** to the Stage-A Swin-B core (summary sha `18be17ac…`). Any reading of the
deployed number as the output of the strict `v4/v6/v7/v8/v9` gate chain is wrong (that chain matches
the core on only 112/256). Manuscript/appendix text must not imply the strict-v9 gate is the deployed
core. (Gal open question Q2: what created the alias, and was it intentional.)

## D-3 — evaluator-family mixing risk
0.7642 (partition-invariant, family A) and 0.4543 (official no-agg, family B) are the **same
predictions** under different evaluators. Any historical table placing these side by side is invalid.
See `GAL_EVALUATOR_PARITY_REPORT.md`. Not a result error — a labeling hazard to fix before submission.

## D-4 — provenance gaps that remain honest limitations
- Training scene/pair manifests: `NEVER FOUND` → end-to-end training reproducibility stays **partial** (T3).
- Literal launch argv + release env dump + git SHA: `NEVER FOUND / UNLINKED` → command is STRONGLY
  SUPPORTED, not PROVEN.

## Validity of the original result
The original deployed RWTD result **remains scientifically valid and correctly described**. Nothing
here impugns the reported 0.7642 partition-invariant mIoU. The correction is to **our interim
reproducibility verdict**, which under-reported reproducibility by testing a different pipeline.

## Freeze list (do not edit until user reviews)
- `SCIENTIFIC_FLAGS.md` SF-10 wording.
- `FULL_REPRODUCIBILITY_CLOSURE_REPORT.md` "learner not reproducible" headline.
- `CHECKLIST_YES_EVIDENCE.md` items #1/#3 rationale (currently justified by SF-10).
- `EXPERIMENT_REGISTRY.yaml` rows marked `CANONICAL-BUT-UNDER-REPRODUCED (SF-10)`.
These live on branch `reproducibility-closure`; this branch (`gal-artifact-verification`) records the
correction without rewriting them, pending user decision.
