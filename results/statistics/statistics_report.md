# Paired statistics report

Bootstrap: 10000 replicates, seed 0, image-level paired percentile CI.

## Feature Table-1 (fixed-253), paired vs SAM2.1-small

| source | mIoU (95% CI) | ARI | Δmurl vs SAM-s (mIoU) | sig | dz |
|---|---|---|---|---|---|
| sam2.1-small | 0.8901 [0.8715,0.9076] | 0.8100 | — | — | — |
| sam2.1-large | 0.8353 [0.8076,0.8625] | 0.7255 | 0.0548 | True | 0.254 |
| dinov3 | 0.8660 [0.8492,0.8812] | 0.7632 | 0.0242 | True | 0.156 |
| dinov2 | 0.7487 [0.7298,0.7675] | 0.5525 | 0.1414 | True | 0.74 |
| clip | 0.7068 [0.6864,0.7270] | 0.4836 | 0.1834 | True | 0.938 |
| rgb-lab-gabor | 0.6547 [0.6296,0.6791] | 0.4037 | 0.2355 | True | 1.128 |
| random | 0.3300 [0.3280,0.3319] | 0.0003 | 0.5601 | True | 3.81 |
| mask2former | 0.8223 [0.7939,0.8499] | 0.7109 | 0.0679 | True | 0.285 |

## Proposal-route paired comparisons (RWTD full-256)

| comparison | metric | Δmurl | 95% CI | sig | dz |
|---|---|---|---|---|---|
| repair_vs_norepair | miou | +0.0184 | [+0.0022,+0.0371] | True | 0.129 |
| repair_vs_norepair | ari | +0.0212 | [+0.0020,+0.0427] | True | 0.127 |
| repair_vs_learned_single_selector | miou | +0.0649 | [+0.0234,+0.1056] | True | 0.193 |
| repair_vs_learned_single_selector | ari | +0.1395 | [+0.0863,+0.1919] | True | 0.324 |
| repair_vs_simple_medoid_single | miou | +0.0278 | [-0.0153,+0.0696] | False | 0.081 |
| repair_vs_simple_medoid_single | ari | +0.1638 | [+0.1059,+0.2211] | True | 0.352 |
| repair_vs_agglomerative_bipartition | miou | -0.0169 | [-0.0593,+0.0249] | False | -0.049 |
| repair_vs_agglomerative_bipartition | ari | +0.0907 | [+0.0345,+0.1470] | True | 0.194 |
| best_single_oracle_vs_repair | miou | +0.1238 | [+0.0893,+0.1594] | True | 0.432 |
| best_single_oracle_vs_repair | ari | +0.1280 | [+0.0864,+0.1708] | True | 0.372 |
| best_combination_upper_vs_repair | miou | +0.1675 | [+0.1348,+0.2024] | True | 0.599 |
| best_combination_upper_vs_repair | ari | +0.1793 | [+0.1380,+0.2224] | True | 0.515 |

## Classification of differences (data-driven)
- **Clearly supported (CI excludes 0):** all 8 feature gaps vs SAM2.1-small (both metrics); repair>no-repair (both); single-oracle>repair; upper-bound>repair; and the ARI advantage of repair over every no-learning proposal baseline.
- **Uncertain (CI includes 0, positive point est.):** repair_vs_simple_medoid_single::miou (+0.0278).
- **CONTRADICTORY to a 'learned method dominates' reading:** repair_vs_agglomerative_bipartition::miou (-0.0169). Specifically, on **mIoU** the learned repair method is NOT significantly better than the simple medoid-single baseline, and is point-estimate WORSE than agglomerative bipartition — its advantage over no-learning baselines is carried by **ARI**, not mIoU. This narrows the claim to 'better region coherence (ARI)', not 'better overlap (mIoU)'. See SCIENTIFIC_FLAGS SF-02.
- **BLOCKED:** repair-vs-TextureSAM paired test — no retained per-image TextureSAM RWTD CSV.

_Evaluator note: proposal-family numbers are on the permutation-invariant per-image (oracle) scale, paired consistently; not mixed with the official no-agg headline numbers._
