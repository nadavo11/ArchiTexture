# arXiv-v1 feature-protocol recovery

Status: **BLOCKED — the primary published result is not bound to a retained full-run artifact.**

## Paper-level specification

The v1 HTML says that the probe extracts frozen multiscale SAM features, average-pools the coarsest map, clusters pooled spatial features with fixed `K=2`, and upsamples labels only for visualization/scoring (Section 4, lines 140--145). Its settings table gives `fpn_2`, 3x3 average pooling with stride 3 to 24x24, and two-way spherical k-means (Appendix H.2, lines 483--493). Table 1 and Section 8.1 print the rounded RWTD row `0.86 / 0.75`.

Archived v1 feature summaries resolve that rounded headline: SAM2 coarse-only is `0.8561 / 0.7472`; SAM3 coarse-only is `0.8235 / 0.6984`; SAM2 flip-average is `0.8278 / 0.7013`; and SAM3 flip-average is `0.8397 / 0.7258` (mIoU / ARI). The headline is consequently consistent with **SAM2 coarse-only**, not SAM3. These summary values do not include the producing executable, per-image output, or result-to-table binding.

The v1 audit appendix simultaneously says the feature route is reproducible only at **retained-summary** level and its compute/artifact table says **"Retained summaries (no rerun)"**. This is decisive: no full RWTD per-image result, population manifest, command, or table-assembly mapping is in the v1 release.

## Candidate implementation recovered from the v1-era release

The SAM3 code path matching the paper's exact 72x72 -> 24x24 spatial arithmetic is present in commit `845ab4632785d047369fda32c17bda1125ef5e28` (`release: publish reproducibility package`, 2026-05-23):

| Field | Recovered candidate | Code evidence |
| --- | --- | --- |
| Backbone | `facebook/sam3` | `sam3_runner.py:25-27`; fixture metadata |
| Feature tensor | `backbone_out["backbone_fpn"][2]`, named `fpn_2` after FPN enumeration | `sam3_feature_cluster_coarse_to_fine_runner.py:1909-1938` |
| Native/pooled shape | fixture records `256x72x72` then `24x24` | `fixtures/genuine_runs/rwtd/per_sample_metrics.csv`, first row |
| Pre-pool normalization | per-spatial-location L2 across channels | `sam3_feature_cluster_coarse_to_fine_runner.py:1932,1948-1953` |
| Pooling | `torch.nn.functional.avg_pool2d(kernel_size=3, stride=3)`, default padding `0`, non-overlapping | `sam3_feature_cluster_coarse_to_fine_runner.py:1967-1987`; settings at `15-24` |
| Post-pool normalization | per-spatial-location L2 across channels | `sam3_feature_cluster_coarse_to_fine_runner.py:1986` |
| Clustering | deterministic cosine two-means; no random restart | `sam3_feature_cluster_coarse_to_fine_runner.py:2000-2024`; `utils/deterministic_clustering.py:48-119,260-376` |
| Initialization | farthest point from normalized global mean, then farthest-point traversal | `utils/deterministic_clustering.py:268-290` |
| Updates/stopping | assigned-vector mean, centroid L2 normalization; unchanged labels or Frobenius centroid shift <= `1e-4`; max 25 | `utils/deterministic_clustering.py:90-109,325-350` |
| Empty clusters | move farthest point from the heaviest cluster; fail if still degenerate | `utils/deterministic_clustering.py:301-322` |
| Output | nearest-neighbour upsample of integer pooled labels | `sam3_feature_cluster_coarse_to_fine_runner.py:708-713,2131-2141` |
| Matching/metrics | score both label permutations and take lexicographically larger `(mIoU, ARI)`; unweighted image mean | `sam3_coarse_vs_fine_scale_probe.py:760-826`; `eval/metrics.py:222-249` |

`Sam3FeatureClusterCoarseToFineGlobalPooledInitCoarseOnlyRunner.generate_feature_clusters` (`...runner.py:675-748`) is the candidate coarse-only primary: it has no SAM-mask refinement and clusters/returns the pooled label map directly.

This is a strong code match for a **SAM3 historical variant**, **not a verified producing-code claim**. The release was imported as one commit, has no prior repository history for the implementation, and no artifact ties this symbol/variant to the Table-1 row. It must not be identified as the SAM2 coarse-only headline executable.

## Flip treatment: recovered semantics, not headline status

`Sam3FeatureClusterCoarseToFineGlobalPooledInitFlipAvgCoarseOnlyRunner` exists in the same release (`...runner.py:1055-1179`). It runs identity, horizontal, vertical, and horizontal+vertical transforms; unflips each resulting feature map; averages the four *pre-pooled normalized feature maps*; L2-normalizes that average; then applies the same 3x3/stride-3 pooling and clustering. It does **not** average predictions or cluster scores. The transform list and unflip-before-average are at lines 930-981; pooling occurs after the average at lines 1096-1100.

The only retained RWTD flip material is a four-image partition fixture (`fixtures/genuine_runs/rwtd/summary.json`) whose recorded local mean is `0.8913394033 / 0.8054747942`. It is not the original 227-image population or a table row. No artifact establishes whether flip averaging fed the v1 RWTD headline; therefore it must be treated as an auxiliary historical variant.

## Figure 2 recovery

The v1 qualitative generator is `scripts/feature_clustering/repro_figure_2.py` at commit `845ab463`, using `feature_cluster_coarse_to_fine_global_pooled_init_coarse_only_sam2` (line 26). It is a different candidate: `facebook/sam2-hiera-small`, `image_embed`/`fpn_2` 256x64x64, pooled 3x3/3 to 21x21. Its panel builder is `rwtd_sam3.utils.visualization.render_feature_cluster_figure2_panel` (`visualization.py:775-806`). The generator assembles Input/PCA/GT/Output, whereas the paper's Figure 2 has Input/Pooled features/Signed margin/Pooled labels/GT. No retained script generates the paper's five-panel layout, no retained input-ID manifest identifies its images, and no retained hashes permit a regeneration check.

## Required hard-stop finding

The exact published RWTD result cannot be reported beyond the paper's rounded `0.86 / 0.75`, cannot be reproduced against its original population, and cannot be cleanly compared to the WACV native run. The missing objects are:

1. full v1 RWTD per-image predictions/metrics and its exact image manifest;
2. v1 table-generation input or manifest binding a result file to the printed row;
3. a command/environment/checkpoint digest for that run;
4. Figure-2 five-panel generator and its source-image IDs.

Accordingly, no final-population rerun, pooled-control sweep, bootstrap, or manuscript decision was performed. Doing so would create a new experiment labelled as a historical reproduction without satisfying the requested provenance gate.
