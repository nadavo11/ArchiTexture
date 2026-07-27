# WACV reproduction report

**Overall: PASS** (18/18 checks passed; 0 failed)

Reproduces retained paper tables from per-image artifacts. No retraining. Proposal bank + learned bundles are off-disk and are NOT regenerated.

## Table 1 (feature clustering, fixed-253)

| source | mIoU | ARI | status |
|---|---|---|---|
| sam2.1-small | 0.8901 | 0.81 | VERIFIED |
| dinov3 | 0.866 | 0.7632 | VERIFIED |
| sam2.1-large | 0.8353 | 0.7255 | VERIFIED |
| mask2former | 0.8223 | 0.7109 | VERIFIED |
| dinov2 | 0.7487 | 0.5525 | VERIFIED |
| clip | 0.7068 | 0.4836 | VERIFIED |
| rgb-lab-gabor | 0.6547 | 0.4037 | VERIFIED |
| random | 0.33 | 0.0003 | VERIFIED |

## Blocked experiments (recorded, not synthesized)
- supervision_scaling (MIQ-01/02/06/07)
- proposal_baselines F1/F2/F3/F5/F6 (MIQ-01/02/06/07)
- topk_curve k in {1,3,5,10} (ranked per-proposal scores not retained)

## Checks
- BLOCKED: blocked/supervision_scaling
