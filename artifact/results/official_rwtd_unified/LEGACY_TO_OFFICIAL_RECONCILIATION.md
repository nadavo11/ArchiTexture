# Legacy → official reconciliation ledger

Every RWTD value that has appeared in a previous paper version, table, audit report, README, or
result folder, with its precise status. **Superseded is not the same as false** — the categories
below are distinct and are used exactly.

## Status categories

| Status | Meaning |
| --- | --- |
| `STILL NUMERICALLY IDENTICAL UNDER UNIFIED EVALUATION` | The number is unchanged by the switch and remains correct |
| `SUPERSEDED BY UNIFIED EVALUATION` | Correctly computed under an earlier convention; replaced for current use |
| `HISTORICAL RELEASED-EVALUATOR REPRODUCTION` | A faithful reproduction of prior-work scoring; keep for that purpose only |
| `UNSUPPORTED — DO NOT USE` | No artifact produces it; must never appear |
| `BLOCKED / UNVERIFIED` | The underlying experiment was never run |

## Ledger

| Legacy value | Where it appeared | Old evaluator convention | Old value | Official unified value | Status | Reason |
| --- | --- | --- | ---: | ---: | --- | --- |
| `0.8901` | `feature_parity.tex`, abstract, intro — SAM2.1-small mIoU | Per-image partition evaluator; mIoU over a chosen cluster-to-region assignment | 0.8901 | **0.4676** | `SUPERSEDED BY UNIFIED EVALUATION` | Per-region scoring counts both partition regions, so the complement contaminates each region's average. See the caution below. |
| `0.8100` | same row, SAM2.1-small ARI | Per-image partition evaluator | 0.8100 | **0.8100** | `STILL NUMERICALLY IDENTICAL UNDER UNIFIED EVALUATION` | ARI is invariant to label flipping; verified bit-exact |
| `0.8899` | proposal availability, best single proposal mIoU (253 images) | Per-image partition evaluator | 0.8899 | **0.5178** | `SUPERSEDED BY UNIFIED EVALUATION` | Same mIoU rule change |
| `0.8101` | best single proposal ARI (253 images) | Per-image partition evaluator | 0.8101 | **0.8101** | `STILL NUMERICALLY IDENTICAL UNDER UNIFIED EVALUATION` | ARI invariance; verified bit-exact (0.810135) |
| `0.7682` | automatic pipeline mIoU on 253 images | Per-image partition evaluator | 0.7682 | **0.4935** | `SUPERSEDED BY UNIFIED EVALUATION` | Same mIoU rule change |
| `0.6842` | automatic pipeline ARI on 253 images | Per-image partition evaluator | 0.6842 | **0.6842** | `STILL NUMERICALLY IDENTICAL UNDER UNIFIED EVALUATION` | Verified bit-exact (0.684167) |
| `0.7642 / 0.6804` | `proposal_results.tex` — automatic pipeline, 256 images | Per-image partition evaluator, 256-image population | 0.7642 / 0.6804 | **0.4935 / 0.6842** | `SUPERSEDED BY UNIFIED EVALUATION` | Both the scoring rule and the population changed (256 → 253) |
| `0.4645 / 0.7013` | `sec 07`, `proposal_swap.tex` — our method | Released TextureSAM evaluator, method-dependent denominator (426 of 506 regions) | 0.4645 / 0.7013 | **0.4935 / 0.6842** | `HISTORICAL RELEASED-EVALUATOR REPRODUCTION` | Faithful reproduction of prior-work scoring; superseded because the denominator varied by method and the partition's second region was never serialized |
| `0.4684 / 0.6163` | `sec 07` — TextureSAM comparator | Released TextureSAM evaluator (493 of 506 regions) | 0.4684 / 0.6163 | **0.4564 / 0.6005** | `HISTORICAL RELEASED-EVALUATOR REPRODUCTION` | Same; the change is purely the fixed denominator (13 uncovered regions now score zero) |
| `0.4611 / 0.6966` | `proposal_swap.tex` — our method, 256 images | Released TextureSAM evaluator, 256-image population | 0.4611 / 0.6966 | **0.4935 / 0.6842** | `HISTORICAL RELEASED-EVALUATOR REPRODUCTION` | Different population and convention |
| `0.1630 / 0.2206` | default SAM comparator | Released TextureSAM evaluator | 0.1630 / 0.2206 | **0.1630 / 0.2206** | `STILL NUMERICALLY IDENTICAL UNDER UNIFIED EVALUATION` | It already covered all 506 regions, so no rule change affects it |
| `0.9317 / 0.8597` | `oracle_recoverability.tex` — best finite-family candidate, 256 images | Per-image partition evaluator | 0.9317 / 0.8597 | **0.5137 / 0.8609** | `SUPERSEDED BY UNIFIED EVALUATION` | mIoU rule change; ARI differs only by population (256 → 253) |
| `0.8880 / 0.8083` | `oracle_recoverability.tex` — best single proposal, 256 images | Per-image partition evaluator | 0.8880 / 0.8083 | **0.5178 / 0.8101** | `SUPERSEDED BY UNIFIED EVALUATION` | Same |
| `0.6862 / 0.2575` | `oracle_recoverability.tex` — best grouped candidate | Per-image partition evaluator | 0.6862 / 0.2575 | **0.3490 / 0.2563** | `SUPERSEDED BY UNIFIED EVALUATION` | Same |
| `+0.0184 / +0.0212` | abstract — repair gain over unrepaired core | Per-image partition evaluator, 256 images | +0.0184 / +0.0212 | **+0.0031 (n.s.) / +0.0231** | `SUPERSEDED BY UNIFIED EVALUATION` | Under the official evaluation the mIoU gain is **not statistically supported** (p = 0.28); the ARI gain is (p = 0.002) |
| `+0.0995 ARI` | `sec 07` — paired gain vs TextureSAM | Released evaluator, overlap-restricted 426 regions | +0.0995 | **+0.0837 (506 regions)** | `SUPERSEDED BY UNIFIED EVALUATION` | Recomputed on the full fixed denominator with both partition regions |
| `0.8045 / 0.7003` | claimed texture-homogeneity fixed rule | — | — | — | `UNSUPPORTED — DO NOT USE` | No artifact anywhere produces these values; the baseline was recorded `BLOCKED` and never run |
| `0.0854` | claimed availability-to-use mIoU gap | — | — | — | `UNSUPPORTED — DO NOT USE` | Depends on the value above |
| `0.9197 / 0.8416` | claimed finite-family oracle | — | — | — | `UNSUPPORTED — DO NOT USE` | Contradicted: the artifact gives 0.9319/0.8609 under the old convention and 0.5137/0.8609 officially |
| `0.4700 / 0.6200` | seen in earlier drafts | — | — | — | `UNSUPPORTED — DO NOT USE` | No aggregate anywhere equals these; likely rounded restatements |
| F1/F2/F3/F5/F6 proposal baselines | `results/proposal_baselines/summary.csv` | — | — | — | `BLOCKED / UNVERIFIED` | Recorded `BLOCKED`; never run |
| top-k availability curve, k ∈ {1,3,5,10} | `results/proposal_availability/` | — | — | — | `BLOCKED / UNVERIFIED` | Ranked per-proposal scores were not retained |

## The one caution that matters most

**mIoU changes for every binary-partition row; ARI changes for none.**

ARI is invariant to label flipping, so scoring a partition as one side or as both sides gives the
same value. Verified bit-exact for all 8 feature rows and all 5 partition-based proposal rows.

Unified mIoU, by contrast, averages each region over both partition regions, so its dynamic range
compresses badly:

| Metric | Range across the 21 partition rows |
| --- | --- |
| Unified mIoU | 0.3234 … 0.5178 (span **0.19**) |
| Unified ARI | 0.0003 … 0.8609 (span **0.86**) |

Two consequences that must not be walked into:

1. **The random-feature control stops separating on mIoU** — 0.3234 against 0.4676 for the best
   representation. It separates cleanly on ARI (0.0003 against 0.8100).
2. **The frozen-feature ordering flips on mIoU.** By unified mIoU the top rows are DINOv2 (0.4752),
   DINOv3 (0.4734), SAM2.1-small (0.4676). The claim "SAM2.1-small is strongest" is **false under
   unified mIoU** and **true under unified ARI** (0.8100 > 0.7632 > 0.7255).

The frozen-feature headline must therefore be stated on **ARI**. This is a property of the scoring
rule, not a finding about the representations — both orderings come from identical predictions.
