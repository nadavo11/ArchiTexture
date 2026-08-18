# FPN level and fusion results — unified evaluation

Every arm scored by `scripts/eval_rwtd_unified.py::score_method` on the **same 253 images and 506
annotated regions** as the rest of the official package. Each arm is a binary partition, serialized as
mask + exact complement. **All 506 regions enter every aggregate** (`n_regions_with_eligible_prediction`
= 506 for all 11 arms).

- Commit: `42b3ce8aea87a08fb36655dc2180c81905618bd6`
- Scorer: `scripts/eval_rwtd_unified.py::score_method`
- Label-map source: `results/feature_protocol_recovery/fpn_ablation/label_maps/label_maps_64_and_native.npz`
- Exported masks: `artifact/results/fpn_unified_masks/<ARM>/mask_0_<id>.png`
- Machine-readable: `fpn_unified_levels_and_fusion.csv`, `fpn_unified_paired_statistics.json`,
  `fpn_unified_per_image.csv`, `fpn_unified_meta.json`
- Reproduce: `python scripts/eval_fpn_unified.py`

**Validation.** The `fpn_2` arm reproduces the official package's SAM2.1-small row exactly
(ARI 0.809959, mIoU 0.467601), and every arm's unified ARI reproduces the retained ablation summary
bit-for-bit. The export, upsample, and scoring chain is therefore verified end to end.

## Single-level results

| Level | Native grid | Native ARI / mIoU | Matched-64 ARI / mIoU | Regions |
| --- | --- | ---: | ---: | ---: |
| `fpn_0` | 256×256 | **0.1552 / 0.3408** | **0.2908 / 0.3641** | 506/506 |
| `fpn_1` | 128×128 | **0.2737 / 0.3648** | **0.4477 / 0.3949** | 506/506 |
| `fpn_2` | 64×64 | **0.8100 / 0.4676** | **0.8100 / 0.4676** | 506/506 |

`fpn_2` is already 64×64, so its native and matched entries are the **same unified computation** —
verified by exact per-region equality of both metrics (`fpn2_native_equals_matched: true`).

Six-decimal values are in `fpn_unified_levels_and_fusion.csv`.

## Fusion results, all on the matched 64×64 grid

| Fusion | ARI | mIoU | Regions |
| --- | ---: | ---: | ---: |
| `fpn_0 + fpn_1` (C01) | 0.461852 | 0.396889 | 506/506 |
| `fpn_0 + fpn_2` (C02) | 0.657307 | 0.435668 | 506/506 |
| `fpn_1 + fpn_2` (C12) | **0.790737** | **0.459877** | 506/506 |
| all three (C012) | 0.702507 | 0.443253 | 506/506 |
| late consensus (E012) | 0.652569 | 0.430666 | 506/506 |
| *(reference)* `fpn_2` alone | **0.809959** | **0.467601** | 506/506 |

**No fusion reaches `fpn_2` alone on either metric.** The strongest, C12, is below it on both.

## Paired statistics — 506 annotated regions

Seed **0**, **20,000** bootstrap draws and **20,000** permutations. Unit = one annotated region.
Differences are first-named minus `fpn_2`.

| Comparison | Metric | Mean diff | 95% CI | p | W / T / L |
| --- | --- | ---: | --- | ---: | --- |
| `fpn_1 − fpn_2`, native | ARI | −0.536248 | [−0.564983, −0.507259] | <0.001 | 36 / 0 / 470 |
| | mIoU | −0.102839 | [−0.111015, −0.095023] | <0.001 | 33 / 0 / 473 |
| `fpn_1 − fpn_2`, matched | ARI | −0.362278 | [−0.390152, −0.334219] | <0.001 | 54 / 0 / 452 |
| | mIoU | −0.072692 | [−0.080524, −0.065308] | <0.001 | 52 / 0 / 454 |
| `fpn_0 − fpn_2`, native | ARI | −0.654738 | [−0.680994, −0.627195] | <0.001 | 20 / 0 / 486 |
| | mIoU | −0.126810 | [−0.135082, −0.118855] | <0.001 | 20 / 0 / 486 |
| `fpn_0 − fpn_2`, matched | ARI | −0.519205 | [−0.548999, −0.488644] | <0.001 | 26 / 0 / 480 |
| | mIoU | −0.103485 | [−0.111971, −0.095343] | <0.001 | 25 / 0 / 481 |
| `C12 − fpn_2` | ARI | −0.019222 | [−0.037278, −0.000754] | 0.043 | 186 / 0 / 320 |
| | mIoU | −0.007724 | [−0.012840, −0.002917] | 0.002 | 187 / 0 / 319 |

Every interval excludes zero and every difference is negative. **`fpn_2` is significantly better than
every other single level on both grids, and significantly better than the strongest fusion.**

Note this is *stronger* than the earlier ablation, which found the best fusion to be a null result.
On the common scorer with 506 paired regions, C12 is significantly worse rather than merely not better.

## Supported conclusions

1. **Layer ordering is supported:** `fpn_2` > `fpn_1` > `fpn_0` on both grids, all pairwise
   differences significant.
2. **Resolution matching helps the finer levels but does not close the gap:** matching lifts `fpn_0`
   ARI by +0.1355 and `fpn_1` by +0.1740, yet both remain 0.36–0.52 ARI below `fpn_2`.
3. **No fusion claim is supported.** No fusion beats `fpn_2`; the closest is significantly worse.
4. **Coarseness alone does not explain it.** Coarsening is what the finer levels *gain* from, and they
   still lose. The result should be stated as a property of the selected level, not of resolution.

## Qualitative panel

`fpn_unified_qualitative_panel.pdf` / `.png`, manifest `fpn_unified_qualitative_manifest.json`.
Built from the unified prediction exports, annotated with **unified ARI / mIoU only** — no legacy
evaluator numbers appear on the panel. Per-image score = **mean over that image's two annotated-region
rows**. Cases chosen by deterministic argmax/argmin on unified per-image ARI: image 268 (best
`fpn_2`), **319** (largest `fpn_0` advantage), 451 (largest `fpn_2` advantage), 391 (median).

### Image 319 remains a genuine counterexample

Under the common scorer, per image:

| Arm | ARI | mIoU |
| --- | ---: | ---: |
| `fpn_0` matched to 64 | **0.8098** | **0.4647** |
| `fpn_1` matched to 64 | 0.4687 | 0.4044 |
| `fpn_2` | 0.1578 | 0.3416 |
| `fpn_0` native | 0.0869 | 0.3452 |

`fpn_0` matched beats `fpn_2` on **both** metrics, and image 319 is **rank 1 of 253** by that
advantage — it is selected by the deterministic argmax, not retained by hand.

One precision the caption must keep: the counterexample holds for `fpn_0` **matched to 64×64**. The
**native** `fpn_0` arm does *not* beat `fpn_2` on ARI (0.0869 < 0.1578) on this image.
