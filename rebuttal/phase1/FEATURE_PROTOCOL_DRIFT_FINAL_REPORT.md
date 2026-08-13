# Feature protocol drift final report

## A. What arXiv v1 actually specified

arXiv v1 specifies coarse pooled `fpn_2` features, 3x3 average pooling with stride 3 to a 24x24 grid, two-way spherical k-means, and label upsampling only for visualization/scoring. It reports RWTD as approximately `0.86 mIoU / 0.75 ARI`. The paper is [arXiv:2606.14755v1](https://arxiv.org/html/2606.14755v1), Section 4, Figure 2, Section 8.1, Appendix C, and Appendix H.2.

The closest code match is the SAM3 candidate in `ARXIV_V1_FEATURE_PROTOCOL_RECOVERY.md`; it is **not proven to be the producing code** for the table row.

## B. What current WACV uses

The current fixed-253 runner is `scripts/feature_clustering/run_fixed253_feature_controls.py` (introduced in `b1e071de021398765186bc71a84213634706274b`). It imports the untracked `control_feature_probe.py` and runs:

`facebook/sam2.1-hiera-small` -> `fpn_2`/`image_embed` `[256,64,64]` -> identity bilinear operation to `[64,64]` -> per-location L2 -> deterministic cosine K=2 -> nearest label upsample -> permutation-invariant mIoU-then-ARI.

It uses 253 common RWTD IDs. The retained output `outputs/rebuttal/feature_probe_controls_rwtd_fixed253/summary.json` gives `0.890140 / 0.809959` for SAM2.1-small. It has no average pooling or flip averaging.

| Property | arXiv-v1 candidate primary | arXiv flip candidate | Current WACV |
| --- | --- | --- | --- |
| Backbone | `facebook/sam3` | `facebook/sam3` | `facebook/sam2.1-hiera-small` |
| Feature | `backbone_fpn/fpn_2` | same | `fpn_2` / `image_embed` |
| Native grid | 256x72x72 | 256x72x72 | 256x64x64 |
| Pooling | average 3x3, stride 3, padding 0 | same | none |
| Cluster grid | 24x24 | 24x24 | 64x64 |
| Flip | none evidenced | identity+hflip+vflip+hvflip feature average | none |
| Normalization | L2 before and after pool | additionally after aligned feature average | L2 before clustering |
| Clustering | deterministic cosine K=2 | same | deterministic cosine K=2 |
| RWTD result | only rounded `0.86/0.75` | not retained at population level | `0.890140/0.809959`, n=253 |

## C. How the drift occurred

Git establishes a sequence, not an intent: the pooled SAM3 suite was imported in the 2026-05-23 release commit `845ab463`; the native, matched-control fixed-253 runner was added in the 2026-07-27 commit `b1e071de`; Figure 1 was rebuilt around that runner in `3bacc53bbf9aab383beaf109e0f50df89a4f0bb8` on 2026-08-13. There is no commit message, manifest, or issue that records a deliberate replacement of the arXiv diagnostic. Thus the replacement is an observed protocol drift, not a documented decision.

## D. Exact historical reproduction

**Not possible.** The v1 artifact inventory explicitly says retained summaries/no rerun. The repository has no full original RWTD feature output or table-binding manifest. The four-image flip fixture is insufficient.

## E. Final-population controlled comparison

Only the native result exists under a retained, population-level final protocol: `0.890140 / 0.809959`, n=253. Pooled, pooled+flip, paired differences, bootstrap CIs, and runtime were deliberately not generated, because the exact historical run cannot be bound to its published source artifact.

## F. Cross-representation pooled controls

Not run. A common pooled protocol would require a new implementation policy for disparate source grids and cannot be presented as a faithful historical reproduction before the provenance gate is met.

## G. Pooling ablation

The old claim **“coarse pooled > finer native” is HISTORICAL ONLY / UNVERIFIED**. The retained sensitivity output uses a different SAM2.1 experiment (pool factors 1/2/4/8, MiniBatchKMeans and a spatial fit subsample) and does not establish the published SAM3 3x3 pooled result. It must not be used to reinstate or reject the claim.

## H. Figure provenance

The closest v1 Figure-2 generator is `scripts/feature_clustering/repro_figure_2.py` at `845ab463`, but it is not the published five-panel generator and cannot reproduce Figure 2. The current Figure-1 generator is `scripts/figures/build_figure1.py` (`3bacc53b`, working-tree file), and explicitly uses the native SAM2.1-small 64x64 method (lines 2-18, 86-125). It must not be represented as a pooled visualization.

## I. Scientific interpretation

The repository presently supports a strong native-grid matched-control diagnostic, but it does not support either continuity with the paper's pooled diagnostic or a claim that pooling was empirically beneficial. Those are different scientific claims and must remain separate.

## J. Recommendation

**INSUFFICIENT EVIDENCE — STOP BEFORE WRITING**

No manuscript number should change yet. Needed to resume: retrieve the original v1 full result directory (including per-image file and manifest), the table assembly source, and the Figure-2 source package, or obtain a signed archival statement that identifies the exact command/checkpoint/population. Then rerun the frozen recovered protocol on the WACV population and controls.

## Files intentionally not created

The requested `results/feature_protocol_recovery/*` files do not exist. Creating them now would violate the hard-stop rule by implicitly certifying an unbound code path as the published one.
