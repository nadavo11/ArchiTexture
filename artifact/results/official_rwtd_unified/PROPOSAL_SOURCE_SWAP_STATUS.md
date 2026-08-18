# Proposal-source swap — status

**Verdict: the original-bank row maps to an existing official row; the SAM2.1-large source-swap row
cannot be filled, because no prediction artifact for it exists.**

## Original frozen proposal bank

This row is **not a separate result**. It is the same prediction set already reported as
*Learned grouping with safe repair* in the official package — the same directory, not a recomputation:

| Field | Value |
| --- | --- |
| Official row | `Learned grouping with safe repair` (RWTD-14) |
| Prediction artifact | `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/reports/release_swinb_full256_audit/official_export_common253` |
| Proposal-bank content digest | `bbee5007889dd274855a63be33c52a561cbae9152e4e766750458acd0530224c` (9,740 masks) |
| Unified ARI / mIoU | **0.684167 / 0.493525** |
| Eligible regions | 506 / 506 |
| Commit | `42b3ce8aea87a08fb36655dc2180c81905618bd6` |

**Artifact mapping, not a rerun.** Reporting it as a nominally separate row would double-count one
prediction set. If the table keeps a row for it, it must carry the same numbers as the automatic-method
row and say so.

## SAM2.1-large source swap — NOT AVAILABLE

No prediction export exists for a SAM2.1-large proposal bank. Searched: every export directory under
the proposal-space route, every `proposal_bank` tree, and the full repository for swap-run outputs.
There is no directory, no per-image file, and no summary.

The previously tabulated values (`0.5003 / 0.7048` full-256 and `0.5005 / 0.7106` common-253) have
**no backing artifact** — a whole-repository numeric scan returns only coincidental per-image cells in
unrelated files. They are in the same category as the other unsupported values recorded in
`LEGACY_TO_OFFICIAL_RECONCILIATION.md`.

Because there are no saved predictions, this row **cannot be produced by rescoring**. Filling it would
require re-running the deployed pipeline against a newly generated SAM2.1-large proposal bank, which is
a new experiment and outside this task.

## Recommendation

Two defensible options; both avoid an unsupported number:

1. **Drop the table**, and state the modularity point qualitatively without a transfer measurement.
2. **Keep one row** — the original bank — labelled explicitly as the same prediction set as the
   automatic method, and note that a proposal-source transfer test was not run.

Do **not** fill the SAM2.1-large row from the legacy values.

## Confirmation requested in the brief

- Weights and thresholds unchanged: **not applicable** — no swap run exists to compare against.
- Original-bank row byte-identical to *Learned grouping with safe repair*: **yes, it is the identical
  artifact directory**, so the mapping above replaces any recomputation.
