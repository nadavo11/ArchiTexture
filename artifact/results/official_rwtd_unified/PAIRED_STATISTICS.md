# Paired statistics — official unified RWTD evaluation

**Unit of resampling and testing:** one annotated ground-truth region (not image, not mask).
**Test:** paired percentile bootstrap for the interval, paired sign-flip permutation for the p-value.
**Seed:** 0 · **Draws:** 20,000 for both.

Differences are **first-named minus second-named**. Source: `paired_statistics.json`,
per-region values in `rwtd_all_experiments_unified_per_region.csv`.

## 1. Learned grouping with safe repair vs TextureSAM public checkpoint

### Full 506-region comparison

| Metric | Mean diff | 95% CI | p | n | W / T / L |
| --- | ---: | --- | ---: | ---: | --- |
| mIoU | +0.037142 | [+0.011674, +0.062659] | 0.00485 | 506 | 347 / 0 / 159 |
| ARI | +0.083708 | [+0.054395, +0.112881] | 0.00005 | 506 | 362 / 0 / 144 |

### Shared 493-region comparison

Restricted to the regions the comparator actually covers. It emits a mask set and leaves 13 of the
506 regions with no overlapping prediction; under the fixed denominator those score zero. This
restriction removes that effect.

| Metric | Mean diff | 95% CI | p | n | W / T / L |
| --- | ---: | --- | ---: | ---: | --- |
| mIoU | +0.015128 | [-0.008238, +0.038884] | 0.20914 | 493 | 334 / 0 / 159 |
| ARI | +0.065524 | [+0.036958, +0.094000] | 0.00005 | 493 | 349 / 0 / 144 |

### Interpretation — state all three points

1. **The ARI advantage survives the shared-region restriction.** +0.0837 over all 506 regions and
   **+0.0655 over the shared 493**, with the interval excluding zero and the p-value unchanged at the
   resolution floor in both cases. This is evidence of more coherent partitions where both methods
   predict.
2. **The full-set mIoU advantage is largely coverage-driven.** Of the +0.0371 full-set difference,
   roughly **59% comes from the 13 regions the comparator leaves empty** — 2.6% of the data.
3. **The shared-region mIoU difference is not significant.** +0.0151 with a 95% interval of
   [-0.0082, +0.0389] and p = 0.21. On regions both methods address, the mIoU difference is not
   distinguishable from zero.

Charging zero for an unaddressed region is correct, and the full-set numbers are the headline. But
the mIoU margin is a **coverage** advantage, not evidence of better region overlap, and must not be
described as the latter.

## 2. Safe repair vs no repair (learned grouping)

Both on the full 506 regions.

| Metric | Mean diff | 95% CI | p | n | W / T / L |
| --- | ---: | --- | ---: | ---: | --- |
| mIoU | +0.003067 | [-0.002368, +0.008504] | 0.28029 | 506 | 23 / 466 / 17 |
| ARI | +0.023090 | [+0.009156, +0.038237] | 0.00160 | 506 | 28 / 466 / 12 |

**Interpretation.** Safe repair produces a supported improvement in **ARI** (+0.0231, interval
excludes zero, p = 0.002) and **no supported improvement in mIoU** (+0.0031, interval includes zero,
p = 0.28). Any claim that repair improves mIoU is not supported by this evaluation.

## Values that changed from earlier reporting

The manuscript's previous repair figures (+0.0184 mIoU, +0.0212 ARI) came from a superseded
evaluator convention and a different population. The official figures are **+0.0031 mIoU (not
significant)** and **+0.0231 ARI (significant)**.
