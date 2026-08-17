# Paired comparison against TextureSAM

> **SUPERSEDED for paper use — see `artifact/results/rwtd_unified_fixed_denominator.md`.**
> The analysis below is correct as an account of the *released* evaluator, whose denominator is
> method-dependent. The fixed-denominator evaluation scores all methods on all 506 regions and finds
> the ARI difference **not** distinguishable from zero (−0.0100, 95% CI [−0.0444, +0.0233], p = 0.58)
> and the mIoU difference significantly negative (−0.0653, p = 0.001). Convention B in §4 below
> anticipated this. Do not quote the +0.0995 figure as a current claim.

# ARI DIFFERENCE STATISTICALLY SUPPORTED

...under the released evaluator's own aggregation rule, on the ground-truth regions both methods
score. It is **not** robust to one reasonable alternative convention (§4), and the mIoU comparison
**changes sign** between conventions, so no mIoU claim should be made at all. Read §4 before writing.

- Evaluator: `ArchiTexture_NeurIPS_ED_submission_20260502/TextureSAM_upstream_20260303/eval_no_agg_masks.py`,
  imported verbatim; per-region values taken from its own `results` dictionary.
- Predictions: existing saved exports only. Nothing was rerun or regenerated.
- Seed **0**, **20,000** bootstrap resamples, **20,000** sign-flip permutations.
- Machine-readable: `texturesam_paired_comparison.json`, `texturesam_paired_per_region.csv`.

---

## 1. Were the paired inputs available?

Yes. The released evaluator already computes a score for every (image, ground-truth region) pair
internally; only its aggregate is normally printed. Extracting its `results` dictionary gives the
per-region values directly, with no reimplementation of the metric.

**Consistency check.** Averaging the extracted per-region values reproduces each method's published
aggregate to floating-point exactness:

| Method | Published | Recomputed from extracted per-region values | Δ |
| --- | --- | --- | --- |
| TextureSAM | 0.468417 / 0.616292 | 0.468417153 / 0.616292078 | −5e-16 / −9e-16 |
| Ours | 0.464469 / 0.701306 | 0.464468930 / 0.701305702 | −2e-16 / −6e-16 |

## 2. A structural property of the evaluator that must be stated

The released evaluator scores a ground-truth region **only if at least one predicted mask overlaps
it**, and silently drops it otherwise. The two methods therefore have **different denominators**:

| | Ground-truth regions | Scored | Dropped |
| --- | ---: | ---: | ---: |
| TextureSAM | 506 | **493** | 13 |
| Ours | 506 | **426** | 80 |
| Scored for both | | **426** | |

Our exports contain one mask per image; TextureSAM's contain 3.89 on average. A method that emits
more masks covers more regions and is scored on more of them. **The headline 0.4645 vs 0.4684
comparison is therefore not like-for-like** — the two numbers are averages over different sets of
regions. Every paired analysis below is restricted to a common set, which is why the paired
TextureSAM means differ from its headline value.

## 3. Primary analysis — regions scored for both methods (n = 426)

Differences are **ours − TextureSAM**.

| Metric | Ours | TextureSAM | Mean diff | 95% CI | Perm. p | Median diff | Win/Tie/Loss |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| **ARI** | 0.701306 | 0.601776 | **+0.099530** | **[+0.073017, +0.126969]** | **0.00005** | +0.037795 | 321 / 0 / 105 |
| mIoU | 0.464469 | 0.423979 | +0.040490 | [+0.004659, +0.075961] | 0.02845 | +0.005323 | 245 / 0 / 181 |

The ARI interval excludes zero by a wide margin, the permutation p-value is at the resolution floor,
and the method wins on 321 of 426 regions. **This is convincing paired support for the ARI
difference.**

**Independently confirms the retained artifact.** `artifacts/paper_repro/source_data/rwtd_controls/release_common253_paired_significance_official_overlap.csv`
row `final_minus_baseline` records n=426, ΔmIoU +0.0405, ΔARI +0.0995, mIoU 245/0/181, ARI 321/0/105.
Every value reproduces exactly. The paper's existing "+0.0995 ARI, 95% interval [0.0721, 0.1270]" is
confirmed; my interval is [0.0730, 0.1270] under a different seed and resample count.

## 4. Sensitivity — the result is not robust in every direction

Two alternative pairing conventions, same per-region values:

| Analysis | Metric | n | Mean diff | 95% CI | p | Verdict |
| --- | --- | ---: | ---: | --- | ---: | --- |
| **B. Zero-filled** — score a dropped region 0 instead of omitting it | ARI | 493 | −0.010296 | [−0.045573, +0.025104] | 0.565 | **no difference** |
| | mIoU | 493 | −0.067071 | [−0.107923, −0.027328] | 0.0014 | **ours worse** |
| **C. Per image** — average each image's scored regions first | ARI | 253 | +0.065749 | [+0.029897, +0.102389] | 0.00025 | ours better |
| | mIoU | 253 | +0.025330 | [+0.002611, +0.048579] | 0.028 | ours better |

**How to read this honestly.** Convention B overrides the released evaluator's own drop rule and
charges our method zero on the 80 regions its single exported mask never touches. That mostly
penalises the **export format** (one mask per image) rather than partition quality — but it is a
defensible thing for a reviewer to ask for, and under it the ARI advantage disappears.

So:

- The ARI advantage **holds** under the evaluator as released (A) and under per-image pooling (C).
- The ARI advantage **does not hold** if uncovered regions are charged zero (B).
- The mIoU difference is **+0.040 under A, +0.025 under C, and −0.067 under B**. It flips sign. There
  is no defensible mIoU claim in either direction.

## 5. Paper-safe wording

Use this:

> On the 253 shared images, we compare per ground-truth region using the released evaluator. Over the
> 426 regions both methods score, our readout improves ARI by +0.0995 (95% bootstrap CI
> [+0.0730, +0.1270], paired permutation p < 0.001, better on 321 of 426 regions), indicating more
> coherent partitions. We make no claim on mIoU: the released evaluator scores each method only on
> the regions its own masks overlap, and because our method emits a single mask per image while the
> comparator emits several, the mIoU ordering depends on how uncovered regions are treated.

Optional added sentence if you want to pre-empt the obvious follow-up:

> If uncovered regions are instead scored as zero, the ARI difference is no longer distinguishable
> from zero (−0.0103, 95% CI [−0.0456, +0.0251]); we therefore present the coherence gain as
> evidence about the regions both methods address, not as a claim of uniform superiority.

## 6. Do not say

- ~~"our method outperforms TextureSAM"~~ — not supported on mIoU under any convention, and not
  supported on ARI under convention B.
- ~~"our method improves mIoU by 0.040"~~ — that is the overlap-restricted figure and contradicts the
  headline table, where our mIoU is *lower*. Quoting both would be incoherent.
- ~~"ARI improves by 0.085"~~ (0.7013 − 0.6163) — that subtracts two averages taken over **different
  region sets**. The paired figure is +0.0995.
- Any statement implying the two headline numbers are computed on the same regions. They are not:
  493 vs 426.
