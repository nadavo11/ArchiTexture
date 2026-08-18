# Old → unified reconciliation for every RWTD number in the manuscript

One scoring function (`scripts/eval_rwtd_unified.py::score_method`) now produces every row.
253 images · 506 annotated regions · released per-region rule · fixed denominator ·
binary partitions serialized as mask + complement.

## Headline finding: ARI does not change at all; mIoU changes for every partition row

**ARI is bit-identical** between the old per-image partition evaluator and the unified
per-region evaluator, for every method whose output is a binary partition. Verified exactly
on the matched population:

| Experiment | Old ARI (253 images) | Unified ARI | Identical |
| --- | ---: | ---: | --- |
| Best single proposal | 0.810135 | 0.810135 | ✓ |
| Best grouped candidate | 0.256256 | 0.256256 | ✓ |
| Best finite-family candidate | 0.860926 | 0.860926 | ✓ |
| Learned grouping with safe repair | 0.684167 | 0.684167 | ✓ |
| Learned grouping, no repair | 0.661077 | 0.661077 | ✓ |
| All 8 frozen-feature rows | see below | see below | ✓ (all 8) |

The reason is structural, not luck: the adjusted Rand index is invariant to label flipping, so
a binary partition `{A, ~A}` scored against a region gives the same ARI whether you present
one side or both. **Switching evaluators therefore costs the paper nothing on ARI.**

mIoU is a different story and is not invariant — see the caution below.

## Full reconciliation

| Experiment | Analysis | GT builds prediction? | Old mIoU/ARI | Unified mIoU/ARI | Changed? | Why |
| --- | --- | --- | ---: | ---: | --- | --- |
| SAM2.1-small | feature | no | 0.8901 / 0.8100 | 0.4676 / 0.8100 | mIoU only | complement contamination (below) |
| DINOv3-ViT-S/16 | feature | no | 0.8660 / 0.7632 | 0.4734 / 0.7632 | mIoU only | same |
| SAM2.1-large | feature | no | 0.8353 / 0.7255 | 0.4482 / 0.7255 | mIoU only | same |
| Mask2Former-Swin-S | feature | no | 0.8223 / 0.7109 | 0.4511 / 0.7109 | mIoU only | same |
| DINOv2-small | feature | no | 0.7487 / 0.5525 | 0.4752 / 0.5525 | mIoU only | same |
| CLIP ViT-B/32 | feature | no | 0.7068 / 0.4836 | 0.4302 / 0.4836 | mIoU only | same |
| RGB/Lab/Gabor | feature | no | 0.6547 / 0.4037 | 0.3892 / 0.4037 | mIoU only | same |
| Random features | feature | no | 0.3300 / 0.0003 | 0.3234 / 0.0003 | mIoU only | same |
| Best single proposal | availability | **yes** | 0.8880 / 0.8083 | 0.5178 / 0.8101 | both | mIoU rule + full-256 → 253 |
| Best grouped candidate | availability | **yes** | 0.6862 / 0.2575 | 0.3490 / 0.2563 | both | same |
| Best top-k union | availability | **yes** | — | 0.5004 / 0.6996 | new row | not previously tabulated |
| Best repair candidate | availability | **yes** | — | 0.4909 / 0.7432 | new row | not previously tabulated |
| Best finite-family candidate | availability | **yes** | 0.9317 / 0.8597 | 0.5137 / 0.8609 | both | mIoU rule + population |
| Learned grouping with safe repair | automatic | no | 0.7642 / 0.6804 | 0.4935 / 0.6842 | both | mIoU rule + population |
| Learned grouping, no repair | automatic | no | 0.7458 / 0.6592 | 0.4905 / 0.6611 | both | same |
| Learned one-proposal selector | automatic | no | 0.6993 / 0.5409 | 0.4837 / 0.5448 | both | same |
| Medoid single proposal | automatic | no | 0.7364 / 0.5166 | 0.4701 / 0.5214 | both | same |
| Agglomerative grouping | automatic | no | 0.7811 / 0.5896 | 0.4268 / 0.5902 | both | same |
| Spectral bipartition | automatic | no | — | 0.4309 / 0.5933 | new row | not in main table |
| Greedy similarity merge | automatic | no | — | 0.4287 / 0.5224 | new row | not in main table |
| Affinity-threshold CC | automatic | no | — | 0.3527 / 0.3128 | new row | not in main table |
| TextureSAM public checkpoint | automatic | no | 0.4684 / 0.6163 | 0.4564 / 0.6005 | both | fixed denominator (13 uncovered regions) |
| Default SAM2.1-small | automatic | no | 0.1630 / 0.2206 | 0.1630 / 0.2206 | **no** | already covered all 506 regions |

Machine-readable: `rwtd_all_experiments_unified.csv`,
`rwtd_all_experiments_unified_per_region.csv` (506 rows × 23 experiments),
`rwtd_all_experiments_unified_paired.json`.

## Serious caution: unified mIoU is a poor metric for partition methods

The per-region rule averages a region's score over **every** overlapping predicted mask. A
binary partition contributes *both* of its regions to that average, so unless the prediction is
perfect the complement always drags the score toward the middle. The consequence is a badly
compressed dynamic range:

| Metric | Range across all 21 partition rows |
| --- | --- |
| Unified mIoU | **0.3234 … 0.5178** (span 0.19) |
| Unified ARI | **0.0003 … 0.8609** (span 0.86) |

Two concrete symptoms:

1. **The random-feature control stops looking like a control.** It scores 0.3234 unified mIoU
   against 0.4676 for the best frozen representation. Under the old evaluator the gap was
   0.3300 vs 0.8901. The "random collapses" evidence survives only on ARI (0.0003 vs 0.8100).
2. **The feature-table ordering flips.** By unified mIoU the top four are
   DINOv2-small (0.4752), DINOv3 (0.4734), SAM2.1-small (0.4676), Mask2Former (0.4511) — so the
   manuscript's "SAM2.1-small is strongest" claim is **false under unified mIoU**. By unified ARI
   the order is SAM2.1-small (0.8100), DINOv3 (0.7632), SAM2.1-large (0.7255), Mask2Former
   (0.7109), and the claim holds.

This is a property of the scoring rule, not a discovery about the representations. Both
orderings come from the same predictions.

**Recommendation.** Use the one scoring function everywhere, but make **ARI the primary metric**
for the frozen-feature diagnostic, since it is provably unchanged and fully discriminative. If
unified mIoU is reported for those rows, it must carry an explicit note that its dynamic range
is compressed by complement contamination, and the "strongest representation" claim must be
stated on ARI. Do **not** silently swap 0.8901 → 0.4676 and leave the surrounding sentences
unchanged; the ordering claim would become false.
