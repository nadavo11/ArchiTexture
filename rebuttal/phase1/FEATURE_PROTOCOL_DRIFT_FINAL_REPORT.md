# Feature protocol drift final report

## Historical fact

arXiv v1 specifies frozen SAM `fpn_2`, 3x3 average pooling with stride 3 to a 24x24 grid, two-way spherical k-means, and label upsampling only for visualization/scoring. [arXiv v1](https://arxiv.org/html/2606.14755v1) reports the rounded RWTD row `0.86 / 0.75`.

Archived v1 feature summaries resolve that row: SAM2 coarse-only `0.8561 / 0.7472`; SAM3 coarse-only `0.8235 / 0.6984`; SAM2 flip-average `0.8278 / 0.7013`; SAM3 flip-average `0.8397 / 0.7258` (mIoU / ARI). Thus the headline is consistent with SAM2 coarse-only. The historical executable remains unrecoverable: v1 retained summaries, not the full per-image run, command, manifest, or table-assembly binding.

## Current WACV protocol and drift

`scripts/feature_clustering/run_fixed253_feature_controls.py`, introduced in `b1e071de`, uses `facebook/sam2.1-hiera-small` `fpn_2`/`image_embed` `[256,64,64]`, per-location L2 normalization, deterministic cosine K=2, and nearest label upsampling. It has no pooling or flip averaging. Its retained final matched-253 result is `0.890140 / 0.809959`.

Git establishes a sequence rather than intent: the pooled suite appeared in `845ab463` (2026-05-23); the native matched-control runner in `b1e071de` (2026-07-27); and the current Figure-1 generator was rebuilt around native code in `3bacc53b` (2026-08-13). No record documents an intentional replacement.

## Controlled WACV rerun

This is a **published-protocol reimplementation**, not a historical-executable reproduction. It fixes the current SAM2.1-small backbone, final matched RWTD-253 IDs, current label-symmetric evaluator, and deterministic K=2 clustering. Literal published pooling is `avg_pool2d(kernel=3, stride=3, padding=0)`: current `[256,64,64]` `fpn_2` becomes `[256,21,21]`; 24x24 was not forced. Features are L2-normalized across channels before pooling and after pooling. The auxiliary flip variant averages unflipped identity/hflip/vflip/hvflip feature maps before pooling, then L2-normalizes that mean.

| Variant | mIoU [95% bootstrap CI] | ARI [95% bootstrap CI] |
| --- | --- | --- |
| Native grid | 0.890140 [0.871455, 0.907564] | 0.809959 [0.779511, 0.838357] |
| Published pooling | 0.861242 [0.842844, 0.878268] | 0.759042 [0.729847, 0.785968] |
| Published pooling + flip | 0.822764 [0.801276, 0.843332] | 0.695921 [0.662524, 0.728525] |

Paired 10,000-resample bootstrap differences:

| Difference | mIoU [95% CI] | ARI [95% CI] |
| --- | --- | --- |
| pooled - native | -0.028898 [-0.045155, -0.012292] | -0.050917 [-0.076111, -0.024598] |
| pooled+flip - pooled | -0.038479 [-0.059026, -0.019385] | -0.063121 [-0.094403, -0.033525] |

Pooling helps 48/253 images and hurts 205/253 (median mIoU change -0.0360). Flip helps 87, hurts 149, and ties 17 images, but lowers the aggregate result. Exact prediction masks and an exact help/hurt selection panel are retained.

## Pooling conclusion and controls

The old claim **“coarse pooled > native” is NOT CONFIRMED UNDER THE FINAL PROTOCOL**. Under the same backbone, population, evaluator, and clustering, literal pooling worsens both metrics; flip adds further loss. Isolated coherence gains do not outweigh lost boundary detail in aggregate.

Full pooled cross-representation controls are not currently needed: the same-backbone controlled comparison already supports retaining native grid as the WACV primary. Run them only if the manuscript will make pooling a separate scale-effect claim.

## Figure provenance

The closest v1 Figure-2 generator is `scripts/feature_clustering/repro_figure_2.py` at `845ab463`, but it is not the published five-panel generator. The current Figure-1 generator is `scripts/figures/build_figure1.py`, which explicitly uses native SAM2.1-small 64x64 features. It must not be represented as pooled computation.

## Recommendation

**KEEP NATIVE**

The WACV paper may intentionally use the stronger native-grid diagnostic, but must explicitly document the change and present literal published pooling and pooled+flip as controlled historical-protocol variants. No manuscript edits were made in this task.

## Produced artifacts

`results/feature_protocol_recovery/` contains per-image CSVs for all three variants, a combined comparison table, the 10,000-resample summary, 759 exact prediction masks, and a four-row pooling/flip help-hurt panel. The reproducible runner is `scripts/feature_clustering/run_published_protocol_reimplementation.py`.
