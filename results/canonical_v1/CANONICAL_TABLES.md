# Canonical Path B RWTD results (reproducible rerun)

Permutation-invariant per-image scale, 256 images, 3 seeds [1337, 1338, 1339].

## Table 3 — canonical automatic methods (mean +/- seed-std)

| method | mIoU | ARI |
|---|---|---|
| learned grouping | 0.6437 +/- 0.0083 | 0.4945 +/- 0.0123 |
| learned single-selector | 0.576 +/- 0.0123 | 0.4888 +/- 0.0149 |

## Table 2 — no-learning baselines + GT-aided oracles (canonical bank)

| candidate | mIoU | ARI |
|---|---|---|
| largest proposal | 0.8414 | 0.7225 |
| most-balanced proposal | 0.8471 | 0.7664 |
| best single (oracle) | 0.8764 | 0.817 |
| best finite-family (oracle upper) | 0.8965 | 0.8415 |

## Paired (grouping seed1337 vs, mIoU)

- vs_largest: diff -0.1923 [-0.2385,-0.1476] sig=True dz=-0.52
- vs_balanced: diff -0.1981 [-0.2442,-0.1523] sig=True dz=-0.52
- vs_single_oracle: diff +0.2274 [+0.1846,+0.2716] sig=True dz=0.64
- vs_upper: diff +0.2475 [+0.2050,+0.2919] sig=True dz=0.70
