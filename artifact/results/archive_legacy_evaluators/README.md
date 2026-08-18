# ARCHIVED — NOT FOR CURRENT PAPER RESULTS

These results were generated under a superseded evaluator convention and are retained only for
historical reproducibility and audit. **Current RWTD results are in
`artifact/results/official_rwtd_unified/`.**

No number in this directory may be used as a current manuscript result.

## What is here, and why it was superseded

| File(s) | Convention | Why superseded |
| --- | --- | --- |
| `family_b_matched253_end_to_end.{csv,md}` | Released TextureSAM evaluator, as published | Method-dependent denominator: each method averaged only over regions its own masks covered (493 vs 426), so rows are not like-for-like |
| `rwtd_unified_fixed_denominator*.{csv,md,json}` | Fixed denominator, original one-mask serialization | Denominator fixed, but binary-partition methods were still represented by a single saved mask, so their implicit second region counted as a miss |
| `rwtd_unified_complete_partitions*.{csv,md,json}` | Fixed denominator + partition serialization, automatic methods only | Correct convention, but covers only the 10 automatic methods; superseded by the 23-experiment official package |
| `table1_feature_clustering.csv` | Per-image partition evaluator (historical feature probe) | mIoU computed per image over a chosen cluster-to-region assignment, not per annotated region |
| `table2_proposal_availability.csv`, `table3_automatic_methods.csv` | Per-image partition evaluator, 256-image population | Different scoring unit and different population |
| `bootstrap_intervals.csv`, `failure_audit.csv` | Per-image partition evaluator | Statistics and categories computed on per-image scores |

## Important: superseded is not the same as false

- The released-evaluator aggregates are a **faithful reproduction of prior-work scoring**. They were
  independently re-executed and matched their retained values to ~1e-16. They are historically
  correct and superseded only for current cross-method comparison.
- The one-mask fixed-denominator numbers are an **evaluation artifact of incomplete serialization**,
  not a measurement error in the predictions.
- **ARI is numerically identical** between the historical per-image partition evaluator and the
  official evaluator for every binary-partition method, once the population matches. Those ARI values
  did not change.

See `official_rwtd_unified/LEGACY_TO_OFFICIAL_RECONCILIATION.md` for a per-value classification.

## Files still written to `artifact/results/` by historical scripts

`reproduce_main.py` regenerates `table1_feature_clustering.csv`,
`table2_proposal_availability.csv`, and `table3_automatic_methods.csv` at their original paths as
part of the historical analysis-reproduction check. That script was deliberately left unmodified so
its self-check keeps passing. The copies here are the classified ones; the copies at
`artifact/results/` are **legacy-evaluator outputs** and are labelled as such in
`artifact/results/README.md`.
