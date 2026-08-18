# Paired feature-control statistics — unified evaluation

SAM2.1-small against every frozen-feature control, over the **506 annotated regions** of the official
package. Values are read from `rwtd_all_experiments_unified_per_region.csv`; nothing is rescored.

- Seed **0**, **20,000** bootstrap draws, **20,000** permutations
- Unit: one annotated ground-truth region
- Test: paired bootstrap percentile CI + paired sign-flip permutation
- Artifacts: `feature_control_paired_statistics.json`, `feature_control_paired_statistics.csv`
- Reproduce: `python scripts/eval_feature_control_paired.py`

Differences are **SAM2.1-small minus control**; positive favours SAM2.1-small.

## ARI — SAM2.1-small beats every control, all intervals exclude zero

| Control | Mean diff | 95% CI | p | W / T / L |
| --- | ---: | --- | ---: | --- |
| DINOv3-ViT-S/16 | +0.046731 | [+0.024606, +0.068434] | <0.001 | 396 / 0 / 110 |
| SAM2.1-large | +0.084461 | [+0.055615, +0.113897] | <0.001 | 220 / 0 / 286 |
| Mask2Former-Swin-S | +0.099013 | [+0.068364, +0.130558] | <0.001 | 334 / 0 / 172 |
| DINOv2-small | +0.257463 | [+0.229698, +0.284582] | <0.001 | 438 / 0 / 68 |
| CLIP ViT-B/32 | +0.326337 | [+0.298095, +0.353803] | <0.001 | 456 / 0 / 50 |
| RGB/Lab/Gabor | +0.406226 | [+0.376894, +0.434724] | <0.001 | 466 / 0 / 40 |
| Random features | +0.809650 | [+0.788071, +0.829948] | <0.001 | 500 / 0 / 6 |

**All seven intervals exclude zero.** This is the evidence for the ARI-primary headline.

Worth noting the SAM2.1-large row: the mean difference favours SAM2.1-small, yet SAM2.1-large wins on
more regions (286 vs 220). The advantage comes from magnitude, not frequency. Do not describe it as
"better on most images".

## mIoU — two controls are not separated

| Control | Mean diff | 95% CI | p | Excludes zero |
| --- | ---: | --- | ---: | --- |
| DINOv3-ViT-S/16 | −0.005768 | [−0.015337, +0.003444] | 0.224 | **no** |
| SAM2.1-large | +0.019416 | [+0.010326, +0.028553] | <0.001 | yes |
| Mask2Former-Swin-S | +0.016478 | [+0.006871, +0.026081] | <0.001 | yes |
| DINOv2-small | −0.007578 | [−0.020142, +0.004841] | 0.235 | **no** |
| CLIP ViT-B/32 | +0.037437 | [+0.027238, +0.047420] | <0.001 | yes |
| RGB/Lab/Gabor | +0.078380 | [+0.069831, +0.087011] | <0.001 | yes |
| Random features | +0.144171 | [+0.136339, +0.152198] | <0.001 | yes |

**On mIoU, DINOv3 and DINOv2 are not distinguishable from SAM2.1-small** (both intervals include zero,
and both point estimates are marginally negative).

This is the same compression documented in `LEGACY_TO_OFFICIAL_RECONCILIATION.md`: the per-region rule
scores a partition against both of its regions, which squeezes mIoU into a narrow band for every
partition method. **The "SAM2.1-small is strongest" claim must be stated on ARI**, where it holds
against all seven controls with intervals excluding zero.
