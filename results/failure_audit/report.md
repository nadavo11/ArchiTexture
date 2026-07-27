# RWTD operational failure audit (rule-based, precedence taxonomy)

Population: 256 images. Primary threshold T=0.5 (sensitivity at 0.7). SUCCESS (final mIoU≥T) is the terminal bucket; categories 1–7 assigned by precedence to non-success images only. Margin from deployed decision_margin.

## Category counts (T=0.5)

| category | count | fraction |
|---|---|---|
| NO_SUITABLE_CANDIDATE | 2 | 0.0078 |
| GOOD_SINGLE_NOT_SELECTED | 44 | 0.1719 |
| FRAGMENTS_GROUPING_FAILS | 5 | 0.0195 |
| CORRECT_GROUPING_UNDERCOVERAGE | 0 | 0.0 |
| REPAIR_MADE_WORSE | 1 | 0.0039 |
| WRONG_CHOICE_AVAILABLE | 0 | 0.0 |
| LOW_MARGIN_AMBIGUITY | 0 | 0.0 |
| SUCCESS | 204 | 0.7969 |

## Conclusion (only what counts support)
- **Success rate 79.7%.**
- **Evidence absence is rare:** NO_SUITABLE_CANDIDATE = 0.8%.
- **Dominant failure = commitment error:** GOOD_SINGLE_NOT_SELECTED = 17.2%.
- Do not over-claim: the taxonomy is rule-based; a human spot-check column is provided in visual_audit.csv but has NOT been filled (author verification step).

## Limitation
This audit uses the feature-probe/oracle per-image scores (permutation-invariant), which is a different evaluator than the headline official no-agg numbers; category *thresholds* are on this diagnostic scale. Not silently mixed with headline numbers.
