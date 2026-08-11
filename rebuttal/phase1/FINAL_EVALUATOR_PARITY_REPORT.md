# FINAL EVALUATOR PARITY REPORT

Grounded in the handoff `evaluation/official_eval_*.json`, `evaluation/release_manifest.json`
(`run_internal`), `v9_masks/summary.json`, and prior campaign artifacts. Resolves every scale.

## Two evaluator families (non-interchangeable)
- **A. Partition-invariant internal** — `metrics.rwtd_invariant_metrics`, per-image permutation-invariant foreground mIoU/ARI.
- **B. Official no-aggregation** — imported `eval_no_agg_masks.py`, region-level `overall_average_iou` / `overall_average_rand_index`.

## Every value, labeled
| value | family | predictions | population | meaning | comparable to paper Table? |
|---|---|---|---|---|---|
| **0.7642** | A | deployed final (core+rescue) | 256 | `acute_miou` | headline deployed proposal method (family A) |
| 0.6804 | A | deployed final | 256 | `acute_ari` | " |
| **0.7458** | A | v9 core | 256 | `v9_miou` (Stage-A core) | core-only reference |
| 0.6592 | A | v9 core | 256 | `v9_ari` | " |
| **0.4611** | B | deployed final | 256 (512 inst) | official no-agg IoU | only vs other family-B numbers |
| 0.6966 | B | deployed final | 256 | official no-agg Rand | " |
| 0.4645 | B | deployed final | common-253 (506 inst) | official no-agg IoU | " |
| 0.7013 | B | deployed final | common-253 | official no-agg Rand | " |
| 0.4543 | B | Stage-A core (pre-ring) | 256 | official no-agg IoU (core, no rescue) | rescue lifts B: 0.4543→0.4611 |
| 0.8550 | A | upstream baseline `official_0p3` | 256 | `v9_masks` baseline_miou | family-A baseline reference |
| ~0.841 | A | largest-proposal control | 256 | prior campaign | family A |
| 0.876 / 0.888 | A | GT-oracle single-proposal ceiling | 256 | rebuilt / archived | family A availability ceiling |
| 0.54–0.65 | A | **Path-B from-scratch reconstruction** | 256 | superseded (wrong pipeline) | **DO NOT compare to deployed** |

## Invalid historical comparisons (mixed families/pipelines)
- `0.7642` (A) vs `0.4611`/`0.4645` (B) — same predictions, different evaluators.
- Any `acute_*`/`v2_*` vs official `overall_average_iou`.
- Deployed `0.7642` (A) vs Path-B `0.54–0.65` (A but **different, reconstructed pipeline** over a rebuilt bank — not the deployed instance).

## Canonical rule per paper table
- **RWTD proposal-method headline: family A, `acute_miou = 0.7642`, ARI 0.6804, population 256.**
- Any official-evaluator row must be family B end-to-end (deployed 0.4611 full-256 / 0.4645 common-253).
- **One evaluator per table.** Never place a family-A number beside a family-B number without stating the conversion.
