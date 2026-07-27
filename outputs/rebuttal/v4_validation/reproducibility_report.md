# V4 reproducibility report

**Overall: VERIFIED**  (16/16 checks passed)

Scope: retained outputs + derived stats/audit; proposal bank & learned bundles are off-disk (not regenerated)

## Table 1 (frozen-feature controls, fixed-253)

| source | mIoU | ARI | status |
|---|---|---|---|
| sam2.1-small | 0.8901 | 0.8100 | VERIFIED |
| dinov3 | 0.8660 | 0.7632 | VERIFIED |
| sam2.1-large | 0.8353 | 0.7255 | VERIFIED |
| mask2former | 0.8223 | 0.7109 | VERIFIED |
| dinov2 | 0.7487 | 0.5525 | VERIFIED |
| clip | 0.7068 | 0.4836 | VERIFIED |
| rgb-lab-gabor | 0.6547 | 0.4037 | VERIFIED |
| random | 0.3300 | 0.0003 | VERIFIED |

## Table 2/3 (proposal route, RWTD full-256, permutation-invariant per-image)

| variant | mIoU | ARI |
|---|---|---|
| core | 0.7458 | 0.6592 |
| final | 0.7642 | 0.6804 |
| single_oracle | 0.8880 | 0.8083 |
| bank_upper | 0.9317 | 0.8597 |

## Reruns

- paired_stats: VERIFIED
- operational_audit: VERIFIED
