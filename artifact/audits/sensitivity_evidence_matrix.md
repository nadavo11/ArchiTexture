# Existing sensitivity evidence — inventory

**No experiment was run for this file.** It reports only what already exists on disk.

Headline: **five of the six reviewer sensitivity questions already have completed evidence.** Only the
distance metric has none.

## Matrix

| Sensitivity question | Existing evidence? | Result / source | In paper? |
| --- | --- | --- | --- |
| **Feature layer** | **YES**, on the final protocol | All three pyramid levels, native grids: `fpn_2` 0.8901, `fpn_1` 0.5641, `fpn_0` 0.4776 mIoU. `artifact/results/fpn_ablation/` | **Yes** |
| **Spatial resolution** | **YES**, on the final protocol | Matched 64×64 control: `fpn_1` 0.6773, `fpn_0` 0.5719; ordering unchanged. `artifact/results/fpn_ablation/single_matched64_summary.csv` | **Yes** |
| **Multiscale fusion** | **YES**, on the final protocol | Best fusion `fpn_1+fpn_2` 0.8796, ΔmIoU −0.0105, CI [−0.0264, +0.0053] — null. Same bundle | **Yes** |
| **Clustering initialization** | **YES**, but on the earlier 227-image protocol | 5 random seeds, k-means: per-seed mIoU 0.8322 / 0.8547 / 0.8421 / 0.8547 / 0.8493, **spread 0.0225**. `outputs/rebuttal/feature_probe_sensitivity_rwtd_test_227_v2/` | **No** |
| **Alternative clustering algorithm** | **YES**, earlier protocol | **Spectral clustering** 0.8132 / 0.6796 vs k-means 0.8466 / 0.7353 (mIoU/ARI). Same source, config `cluster_spectral` | **No** |
| **Alternative `K`** | **YES**, earlier protocol | **K=3 collapsed to binary** 0.7574 / 0.5726 vs K=2 0.8466 / 0.7353. Same source, config `cluster_k3_collapsed` | **No** |
| **Alternative distance metric** | **NONE** | The code exposes `--metric {cosine,euclidean}` (`scripts/feature_clustering/control_feature_probe.py:166`), but **no euclidean result artifact exists anywhere**. Never run | **No** |
| *(bonus)* Pooling / downsampling | **YES**, earlier protocol | 1× 0.8466, 2× 0.8502, 4× 0.8512, 8× 0.8016 mIoU | **No** |
| *(bonus)* Input resize | **YES**, earlier protocol | original 0.8466, 512 px 0.8447, 1024 px 0.8476 — insensitive | **No** |
| *(bonus)* Failure-audit threshold | **YES** | Full taxonomy at T=0.5 **and** T=0.7. `results/failure_audit/threshold_sensitivity.csv` | Partially (0.5 only) |

## The important caveat

The initialization / algorithm / K / pooling / resize rows all come from **one earlier study**:
`outputs/rebuttal/feature_probe_sensitivity_rwtd_test_227_v2/`, which used

- the **227-image** split, not the final 253-image population;
- an **older probe implementation** with random-seeded initialization and average pooling;
- 14 configurations × 227 images × 5 seeds = 15,890 rows.

Its k-means baseline scores 0.8466, not the paper's 0.8901, because the protocol differs. **These
numbers must not be pooled with the main table.** They are usable as *directional* evidence — "the
conclusion is not an artifact of this particular clustering choice" — and the appendix already
contains precedent for reporting earlier route-specific diagnostics under exactly that framing.

## What this means for the reviewer's concerns

**Already answerable without new experiments:**

- Feature layer, spatial resolution, multiscale fusion — fully, on the final protocol.
- Clustering algorithm: spectral clustering is **worse** (−0.033 mIoU, −0.056 ARI), so the finding is
  not an artifact of choosing k-means.
- `K`: K=3 collapsed is **worse** (−0.089 mIoU, −0.163 ARI), so K=2 is not merely convenient.
- Initialization: across 5 random seeds the spread is 0.0225 mIoU — an order of magnitude smaller than
  the gaps the paper relies on. Worth adding, and it is also the strongest defence of the current
  deterministic initialization, which removes seed variance entirely.

**STILL APPLIES — NOT RESOLVABLE WITHOUT NEW EXPERIMENT:**

- **Distance metric.** No euclidean run exists. Answering it means executing the probe with
  `--metric euclidean`, which is a new experiment and outside this pass's scope. If the writer wants
  it closed, it is a cheap run (the flag already exists), but it must be requested explicitly.

## Suggested appendix sentence

> Earlier route-specific diagnostics on a 227-image split indicate the result is not an artifact of the
> clustering choice: spectral clustering (0.8132 mIoU) and a three-cluster variant collapsed to a
> binary partition (0.7574) both score below two-cluster k-means (0.8466) under that protocol, and
> across five random initializations the spread is 0.0225 mIoU. These runs use an older implementation
> and population and are not pooled with the main comparison. We did not vary the distance metric.
