# Final simple baseline suite

## Built & Verified (F4 family — no-learning grouping over the retained oracle bank readout)

| baseline | mIoU (253) | ARI (253) |
|---|---|---|
| proposal_medoid_single | 0.4673 | 0.5087 |
| affinity_threshold_cc | 0.4664 | 0.3089 |
| spectral_bipartition | 0.4339 | 0.5948 |
| agglomerative_bipartition | 0.4354 | 0.5898 |
| greedy_similarity_merge | 0.4442 | 0.5197 |

## BLOCKED (cannot run without fabricating inputs)

- **F1 largest-valid / F2 most-balanced / F3 texture-homogeneity:** require per-proposal geometry (area, per-region descriptors) from the deployed proposal bank, which is empty on disk (MIQ-02). The retained oracle CSV holds only aggregate per-image scores, not per-proposal masks.
- **F5 linear selector / F6 small MLP:** require the deployed proposal bank + PTD encoder ckpt + learned descriptor bundle (`build_learned_single_selector.py --prompt-masks-root/--ptd-encoder-ckpt/--ptd-learned-bundle`), all off-disk (MIQ-01/02/06/07). Training them on a fabricated bank would not be a fair comparison — not run. Scientific flag SF-05.

## Interpretation
The strongest **no-learning** grouping baseline (medoid-single 0.467 mIoU / spectral 0.594 ARI) sits well below the deployed learned method (final 0.464 mIoU / 0.701 ARI on 253) on ARI and comparable on mIoU. No built baseline outperforms the full method on ARI. The learned-selector comparison (F5/F6) that would isolate 'capacity alone' is BLOCKED.
