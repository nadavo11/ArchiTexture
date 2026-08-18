# `artifact/results/` — status of what is here

## Current RWTD results

**`official_rwtd_unified/` is the single source of truth for every current RWTD number.**
All 23 experiments, one scoring function, 253 images, 506 annotated regions.

Start at `official_rwtd_unified/OFFICIAL_RESULTS_FOR_WRITER.md`.

## Everything else in this directory

| Path | Status |
| --- | --- |
| `official_rwtd_unified/` | **OFFICIAL** — current paper-facing RWTD results |
| `feature_probe_masks/` | **INPUT** to the official package — regenerated frozen-feature predictions (2,024 masks, checksummed) |
| `archive_legacy_evaluators/` | **ARCHIVED** — superseded evaluator conventions, retained for audit only |
| `table1_feature_clustering.csv` | **LEGACY EVALUATOR OUTPUT** — regenerated at this path by `reproduce_main.py`; per-image partition convention, not current |
| `table2_proposal_availability.csv` | **LEGACY EVALUATOR OUTPUT** — same |
| `table3_automatic_methods.csv` | **LEGACY EVALUATOR OUTPUT** — same |
| `bootstrap_intervals.csv`, `failure_audit.csv` | **LEGACY EVALUATOR OUTPUT** — per-image partition convention |
| `fpn_ablation/` | Frozen FPN level/fusion ablation — uses the historical feature-probe metric, not the official evaluator. Supplementary; see its own README |
| `gal_exact_rwtd_reproduction_*`, `gal_full_reproduction_comparison.csv` | Deployed-inference byte-identity reproduction; not RWTD scoring |
| `supervision_scaling.csv` | Recorded-as-blocked placeholder |
| `proposal_primary_claim_audit.md` | Audit report; superseded values, see the official ledger |

## Why the three `table*.csv` files stay at this path

`reproduce_main.py` regenerates them here as part of the historical analysis-reproduction check
(18/18). That script was deliberately **not** modified, so its self-check keeps passing and the
historical reproduction stays intact. Classified copies live in `archive_legacy_evaluators/`.

**They are not current results.** Any RWTD number for the manuscript comes from
`official_rwtd_unified/`.
