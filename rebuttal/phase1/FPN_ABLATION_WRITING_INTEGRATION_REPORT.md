# FPN Ablation Writing Integration Report

## Scope and provenance

The manuscript uses the verified FPN-ablation package recorded as produced from
science commit `cd24e6553469d56343363539b95a68ced082e0d0`. The package manifest,
tables, paired statistics, and qualitative panel were used as the sole source for
the FPN numbers; no numbers were taken from chat. This writing-only integration
does not change the locked primary predictions or scientific outputs.

## Main-paper integration

- **Method — `paper/sections/04_feature_space_recovery.tex`, Procedure paragraph:**
  specifies `fpn_2` as SAM2.1-small's frozen 256-channel `64x64` output (stride
  16 at a 1024-pixel input), identifies it as the decoder's `image_embed`, and
  states per-location L2 normalization, deterministic cosine `K=2` clustering,
  and no primary feature resampling.
- **Layer-choice sentence — same paragraph:** all three frozen pyramid outputs are
  ablated at native and resolution-matched grids; `fpn_2` is strongest in both
  comparisons and simple multiscale fusion has no supported improvement.
- **Results location — `paper/sections/04_feature_space_recovery.tex`:** the
  compact layer-selection block follows the headline diagnostic and representation
  controls, preserving the two-route paper structure.
- **Main table — `paper/tables/fpn_level_ablation.tex`:** the three-row RWTD table
  reports native and matched-64 mIoU for `fpn_0`, `fpn_1`, and bold `fpn_2`.
  Its caption defines the comparison and `matched-64`; its body gives the
  resolution-matching interpretation.
- **Figure 1 wording — `paper/sections/01_intro.tex` and
  `paper/figures/fig_recoverability_loci.tex`:** identifies the source as the
  selected frozen `fpn_2` representation. Figure predictions were not regenerated
  or changed.

## Supplement and algorithm correction

- **Supplement — `paper/appendix.tex`,
  `Frozen Pyramid Level and Multiscale Fusion Ablation`:** records the measured
  `[C,H,W]` inventory (`fpn_0=[32,256,256]`, `fpn_1=[64,128,128]`,
  `fpn_2=[256,64,64]`), bit-exact `fpn_2 == image_embed`, native and matched
  mIoU/ARI, all requested fusion arms, the five paired comparisons, and the
  image-319 counterexample panel from `rebuttal/fpn_ablation/` (the package's
  retained copy of the verified `artifact/results/fpn_ablation` panel).
- **Paired result:** `C12 - fpn_2 = -0.010518` mIoU, 95% CI
  `[-0.026405, +0.005306]`; no predeclared fusion has a statistically supported
  improvement over `fpn_2`.
- **Algorithm box — `paper/sections/04_feature_space_recovery.tex`:** now says to
  extract the selected frozen pyramid map, explicitly notes that SAM2.1-small
  `fpn_2` is already `256x64x64`, and confines spatial alignment to controls where
  required. It retains per-location L2 normalization, deterministic cosine `K=2`,
  nearest-neighbor label upsampling, and permutation matching.

## Audit and validation

- Audited manuscript-facing occurrences of `coarse`, `coarsest`, `64x64`,
  `fpn_2`, `image_embed`, `feature map`, `resize`, and `resampling`. The primary
  path never resizes SAM features; only integer labels are nearest-neighbor
  upsampled, and controls are aligned only where required.
- Page count: **15 pages before; 17 pages after** (the pre-existing PDF was stale
  relative to the already-integrated source; the rebuilt PDF includes the full
  FPN appendix material).
- Five isolated clean Tectonic builds: **PASS** (each produced `main.pdf`).
- Final PDF: `paper/main.pdf`.

## Outcome

| Check | Status |
|---|---|
| Scientific numbers changed | NO |
| Primary result changed | NO |
| Figure 1 predictions changed | NO |
| Build | PASS (5/5) |
| Science provenance commit | `cd24e6553469d56343363539b95a68ced082e0d0` |
| Writing-integration commit | `85526eec7ae5b02d80cf67601d735583b284a15e` |

**FPN ABLATION INTEGRATED AT WACV QUALITY: YES**
