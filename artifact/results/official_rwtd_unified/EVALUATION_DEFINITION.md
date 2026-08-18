# Evaluation definition

**Entry point:** `scripts/eval_rwtd_unified.py::score_method`
**Package commit:** `6ac5c03255e6adb83e5cf2360204ff09b0bfea7b`
**Reproduction:** `python scripts/eval_rwtd_unified.py --output artifact/results/official_rwtd_unified`

Every RWTD mIoU and ARI number in the current manuscript is produced by this one function.
It is stated once here and nowhere else.

## The rule

- **Same population.** All 23 experiments are scored on the same **253 RWTD images** and the same
  **506 annotated regions** (two per image). Population frozen in `rwtd_253_manifest.txt`.
- **Per-region scoring.** Each annotated region is compared against every predicted mask that
  overlaps it. The region's score is the **mean IoU** and the **mean adjusted Rand index** over those
  masks. This is the rule released with TextureSAM: the per-region IoU and ARI are computed by calling
  `eval_no_agg_masks.calculate_metrics_per_gt` unmodified.
- **Eligibility.** A predicted mask is scored against a region if and only if it overlaps it by at
  least one pixel (`np.logical_and(gt, pred).sum() > 0`). Unchanged from the released code.
- **Binary-partition predictions contribute both regions.** A method whose defined output is a binary
  partition is represented by the saved mask **and its exact complement**, not by the single side its
  file format stores. The complement is the logical negation over the full image domain; RWTD ground
  truth tiles every pixel with exactly two labels and has no ignore class, so this is exact.
- **Mask-set predictions contribute the masks they emit.** No complement is synthesized for a method
  that emits an independent set of masks; doing so would invent semantics it does not have.
- **Every region counts.** All 506 regions enter every method's average.
- **A region with no eligible prediction contributes zero.** The released implementation instead drops
  such regions, which makes its denominator depend on the method. That is the one behavioural change.
- **One aggregation path.** The dataset score is the unweighted mean over all 506 region scores, the
  same for all 23 experiments.
- **No ground truth inside the scorer.** Ground truth is never used to construct, orient, select, or
  match a prediction. Label permutation needs no handling: presenting both regions of a partition is
  inherently permutation-free.

## What this evaluator does not do

No Hungarian or best-IoU matching, no proposal aggregation, no candidate search, no post-hoc
selection, no re-thresholding, no resizing, no morphology.

## The failure audit is not another evaluator

The operational failure audit (`scripts/campaign/final_campaign.py::exp6`) computes **no metric of
its own**. It reads per-image score columns and applies threshold comparisons to assign a category
(threshold 0.5, with a 0.7 sensitivity also shipped). It is downstream categorization only.

Note its unit: the audit categorizes **images**, whereas this evaluator scores **regions**. That is a
difference of question, not of metric — a category such as "a good single proposal existed but was
not selected" is defined per image. The audit therefore remains a per-image categorization and must be
described as such. It does not define a second mIoU/ARI evaluator.

## Supervision is a separate axis from scoring

All 23 rows share this scoring function. They differ in whether ground truth was used **upstream, to
build or select the prediction**:

| Category | Rows | GT builds the prediction |
| --- | ---: | --- |
| Frozen-feature diagnostic | 8 | **No** |
| GT-aided ceiling | 5 | **Yes** — ground truth picks the best candidate |
| Automatic method | 10 | **No** |

Same evaluation does not mean same supervision. A ceiling is not a method.
