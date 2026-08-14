# Why `fpn_2`? — frozen FPN level and multiscale-fusion ablation

**Question.** The frozen-feature diagnostic extracts one level of the SAM2.1-small
pyramid. Is the primary result specific to `fpn_2`, or can finer levels or multiscale
fusion do better?

**Experiment.** All three frozen pyramid outputs are compared (a) on their own native
grids and (b) after matching spatial resolution to 64×64, then a predeclared family of
simple deterministic multiscale fusions is tested. Every arm shares one frozen forward
pass per image and the identical readout: per-location channel L2 → deterministic cosine
K=2 Lloyd → nearest-neighbour upscale → permutation-invariant mIoU-then-ARI, over the same
253-image RWTD manifest. Nothing else varies.

**Answer.** `fpn_2` is the strongest single level on **both** grids. Downsampling helps
the finer levels but does not close the gap. No predeclared fusion significantly improves
on `fpn_2`.

## Primary numbers (mIoU, n = 253)

| Level | Native grid | Native | Matched-64 |
| --- | --- | ---: | ---: |
| `fpn_0` | 256×256 | 0.4776 | 0.5719 |
| `fpn_1` | 128×128 | 0.5641 | 0.6773 |
| `fpn_2` | 64×64 | **0.8901** | **0.8901** |

Locked primary: **0.890140 mIoU / 0.809959 ARI**, matching the canonical native artifact
per image, exactly.

Strongest fusion: `fpn_1` + `fpn_2` concatenation = **0.8796** mIoU — paired
ΔmIoU = −0.010518, 95% CI [−0.026405, **+0.005306**]. The CI straddles zero and the point
estimate is negative on both metrics (161 images hurt vs 92 helped), so this is a null
result, **not** a supported improvement. Every other fusion is significantly worse.

Equal-weight vector addition (Experiment D) is **NOT APPLICABLE**: the levels have
different channel dimensions (32 / 64 / 256), and adding a projection to force
compatibility would introduce a new learned/arbitrary component, so it was intentionally
not added.

## Measured pyramid

| Key | Shape [C,H,W] | Stride | Predictor alias |
| --- | --- | ---: | --- |
| `fpn_0` | [32, 256, 256] | 4 | `high_res_feats[0]` |
| `fpn_1` | [64, 128, 128] | 8 | `high_res_feats[1]` |
| `fpn_2` | [256, 64, 64] | 16 | `image_embed` (bit-exact) |

## Caveats a reviewer should know

- `fpn_2` is natively 64×64, so its native and matched rows are the **same computation**
  (`max|A2−B2| = 0` exactly), not independent confirmation. See
  `resolution_control_summary.md`.
- The finer levels do win on a minority of images (`fpn_0` helps on 12/253, `fpn_1` on
  29/253). The qualitative panel deliberately includes image **319**, where `fpn_0` beats
  `fpn_2` by ~0.37 mIoU, alongside the cases where `fpn_2` wins.
- This ablation shows the advantage is not explained by grid density. It does **not**
  isolate whether channel width, semantic depth, or decoder proximity is responsible.

## Contents

| File | What it holds |
| --- | --- |
| `paper_fpn_ablation_table.csv` | Primary level table, 6-decimal |
| `paper_fpn_fusion_table.csv` | Fusion arms + Δ vs `fpn_2` + CIs + help/hurt/tie |
| `paired_statistics.csv` | All 10 paired comparisons, 10,000 bootstrap resamples |
| `help_hurt_counts.csv` | Per-arm helped/hurt/tied counts |
| `*_summary.csv` | Per-block aggregates with 95% CIs |
| `*_per_image.csv` | 253 rows per arm: ID, arm, mIoU, ARI, source/target grid, prediction hash |
| `fpn_inventory.json` | Measured pyramid audit + determinism check |
| `resolution_control_summary.md` | What the native/matched contrast does and does not license |
| `fpn_ablation_qualitative_panel.png/.pdf` | 4×6 panel; PDF is raster-embedded (PIL builder) |
| `qualitative_manifest.json` | Deterministic case-selection criteria and IDs |
| `FPN_ABLATION_MANIFEST.json` | Full provenance + SHA-256 of every packaged file |

## Reproduce / verify

```bash
# Non-destructive: recomputes aggregates from per-image files, re-checks all
# 2783 stored prediction hashes, re-asserts the locked primary. No GPU needed.
python scripts/feature_clustering/run_fpn_level_ablation.py --verify-existing

# Full regeneration from the frozen backbone (~3 min on one A5000)
python scripts/feature_clustering/run_fpn_level_ablation.py
python scripts/feature_clustering/build_fpn_ablation_figure.py
python scripts/feature_clustering/package_fpn_ablation.py
```

Science closed at commit `cd24e6553469d56343363539b95a68ced082e0d0`.
Full report: `rebuttal/phase1/FPN_LEVEL_ABLATION_REPORT.md`.
