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

**USE MEDIAN-FILTERED NATIVE FEATURES**

The predefined channelwise 3x3 median filter improves the native-grid probe under the same backbone, IDs, evaluator, and clustering, with paired bootstrap intervals above zero for both metrics and gains on 168/253 images. Unlike average pooling, it preserves the 64x64 grid. The conditional 5x5 sensitivity check also beats unfiltered native, but its difference from 3x3 is inconclusive; therefore the fixed, predeclared 3x3 operation is the selected median variant. The WACV paper must document both the intentional native-grid change from arXiv v1 and the fixed feature-space median operation. No manuscript edits were made in this task.

## Native-grid spatial median-filter ablation

The implementation is channelwise feature filtering, not mask post-processing:

`SAM2.1-small fpn_2 [256,64,64]` -> current per-location channel-L2 normalization -> `torch.nn.functional.pad(mode="reflect", pad=1)` -> independent stride-one 3x3 spatial median for every channel -> unchanged deterministic cosine K=2 clustering -> nearest label upsampling/evaluation.

The boundary rule is deterministic reflection; the output remains `[256,64,64]`; no post-filter normalization, downsampling, label smoothing, or clustering change is used.

| Variant | mIoU [95% bootstrap CI] | ARI [95% bootstrap CI] |
| --- | --- | --- |
| Native | 0.890140 [0.871455, 0.907564] | 0.809959 [0.779511, 0.838357] |
| Median 3x3 | 0.904378 [0.886395, 0.920629] | 0.834353 [0.804976, 0.861130] |
| Average pool 3x3/stride 3 | 0.861242 [0.842844, 0.878268] | 0.759042 [0.729847, 0.785968] |

Median 3x3 minus native is `+0.014238` mIoU, 95% CI `[+0.002210, +0.026418]`, and `+0.024394` ARI, `[+0.005062, +0.044348]`. It helps 168 images, hurts 85, and ties 0. Median filtering is therefore better than average pooling both numerically and mechanistically: it smooths local feature outliers while retaining the native grid.

Because the predefined 3x3 test was promising, one conditional 5x5 sensitivity check was run: `0.908914` mIoU / `0.840564` ARI, with median5-native paired mIoU `+0.018774 [0.005308, 0.033064]` and ARI `+0.030605 [0.009089, 0.053565]`. It does not justify selecting a larger kernel: median5-minus-median3 is `+0.004536` mIoU with CI `[-0.008885, +0.018881]`. No additional sweep was run.

Exact median masks, per-image metrics, and a panel showing maximum help, maximum hurt, and near agreement are retained under `results/feature_protocol_recovery/median_filter/`.

## Produced artifacts

`results/feature_protocol_recovery/` contains per-image CSVs for all three variants, a combined comparison table, the 10,000-resample summary, 759 exact prediction masks, and a four-row pooling/flip help-hurt panel. The reproducible runner is `scripts/feature_clustering/run_published_protocol_reimplementation.py`.
