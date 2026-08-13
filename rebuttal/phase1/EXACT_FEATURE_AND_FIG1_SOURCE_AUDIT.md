# Exact feature diagnostic and Figure 1 source audit

Repository HEAD at audit time: `8e64f07c58c794281870f950cb0436f4792b032d`
(branch `gal-artifact-verification`). Every claim below was read from code or measured by
execution. Nothing is inferred from the manuscript.

---

## A. Primary feature source

| item | verified value |
| --- | --- |
| runner | `scripts/feature_clustering/run_fixed253_feature_controls.py` |
| runner SHA-256 (working copy) | `f375e66a54fa50e8a3d05494aefb7c0acef2484a81cc310c123b9292c5880930` |
| tracked | yes; working copy is byte-identical to the committed blob `9fcd5b5547aba621871e5ee957b4e21fee355861` |
| introduced in | commit `b1e071de` — *"rebuttal V4: complete evidence + provenance package (P1-P6)"* |
| model identifier | `facebook/sam2.1-hiera-small` (`SOURCES["sam2.1-small"]`, `control_feature_probe.py:44-48`) |
| adapter class | `Sam2FrozenPyramidFeatureExtractor` — `src/rwtd_sam3/models/frozen_sam_pyramid_extractor.py:228`, constructed through `build_frozen_sam_pyramid_extractor` (line 83) |
| feature key | `fpn_2` |
| what `fpn_2` is | the adapter reads the official SAM-2 predictor's `_features` dict, takes `image_embed` + the two `high_res_feats`, sorts the three levels by `H*W` descending, and names the **coarsest** level `fpn_2` (lines 293–330). For SAM-2 that coarsest level **is** `image_embed`. The expected alias is confirmed. |
| **feature tensor shape** | **`[256, 64, 64]`** — measured, not assumed (see below) |
| channel count | 256 |
| spatial dimensions | 64 × 64 |
| population | RWTD raw-256 (`datasets/RWTD`, `split="all"`, via `iter_rwtd_samples`) restricted to the common-253 ids |
| result artifacts | `outputs/rebuttal/feature_probe_controls_rwtd_fixed253{,_addamodel,_dinov3,_mask2former}/` — 253 samples each |

### Measured shapes (executed on RWTD image `1`, 256×256 input)

```
adapter class : Sam2FrozenPyramidFeatureExtractor
fpn_2 : (256, 64, 64)   float32     <- the tensor used
fpn_1 : (64, 128, 128)  float32
fpn_0 : (32, 256, 256)  float32
```

`fpn_2` is 64×64 because the SAM-2 predictor resizes its input to the model's own 1024×1024 grid
internally; it is **not** produced by resizing anything in this repository.

### Is SAM-small spatially resized at all? No.

`control_feature_probe.py:100-104` calls
`F.interpolate(x, size=(64,64), mode="bilinear", align_corners=False)` on the already-64×64 tensor.
Executed check:

```
interp identity (bitwise): True     max abs diff: 0.0
```

The call is a **bit-exact no-op** for SAM2.1-small. It exists so that the same code path can place
non-SAM controls (DINOv2/DINOv3/CLIP patch grids, Mask2Former pixel-decoder, handcrafted, random) on
the shared 64×64 comparison grid. **The manuscript must not describe the SAM-small map as being
resized to 64×64.**

### Table 1 binding

All eight rows reproduce from the four retained artifact directories to the printed precision:

| source | artifact mIoU / ARI | Table 1 | match |
| --- | --- | --- | --- |
| sam2.1-small | 0.890140 / 0.809959 | 0.8901 / 0.8100 | ✅ |
| dinov3 | 0.865959 / 0.763228 | 0.8660 / 0.7632 | ✅ |
| sam2.1-large | 0.835297 / 0.725498 | 0.8353 / 0.7255 | ✅ |
| mask2former | 0.822268 / 0.710945 | 0.8223 / 0.7109 | ✅ |
| dinov2 | 0.748707 / 0.552496 | 0.7487 / 0.5525 | ✅ |
| clip | 0.706754 / 0.483622 | 0.7068 / 0.4836 | ✅ |
| rgb-lab-gabor | 0.654679 / 0.403733 | 0.6547 / 0.4037 | ✅ |
| random | 0.329998 / 0.000309 | 0.3300 / 0.0003 | ✅ |

### Two provenance gaps (flagged, not blocking)

1. **`scripts/feature_clustering/control_feature_probe.py` is untracked** (SHA-256
   `9d62c0ec48abae21ebeb1768ee153cdf6de5dce6831dbc3890e2b8a9e4bdc9dd`). The committed primary runner
   imports `SOURCES` and `FrozenSource` from it, so the tracked entry point depends on an uncommitted
   file. It should be committed.
2. **The population file `/tmp/ids253.txt` referenced by `config.json` is ephemeral and gone.** The
   253-id population is still fully recoverable from the `crop_name` column of the retained
   `per_sample_metrics.csv`, and was used that way for verification.

---

## B. Exact clustering algorithm (source-backed)

Files: `P` = `scripts/feature_clustering/src/rwtd_sam3/models/sam3_coarse_vs_fine_scale_probe.py`,
`D` = `scripts/feature_clustering/src/rwtd_sam3/utils/deterministic_clustering.py`,
`C` = `scripts/feature_clustering/control_feature_probe.py`,
`M` = `scripts/feature_clustering/src/rwtd_sam3/eval/metrics.py`.

| # | item | code | verified behaviour |
| --- | --- | --- | --- |
| 1 | tensor entering clustering | `C:100-105` → `P:cluster_embedding_map_kmeans:684` | `[256, 64, 64]` float32, already L2-normalized per location |
| 2 | flattening / layout | `P:721` | `reshape(C, H*W).T` → `[4096, 256]`, row-major over (y, x) |
| 3 | L2 normalization axis | `C:105` `F.normalize(x, dim=1)` (channel axis of `[1,C,H,W]`); again in `D:86` via `l2_normalize_rows` (`D:38-45`, `axis=1` of `[N,C]`) | per-location unit vectors; measured mean ‖v‖ = 1.0 |
| 4 | similarity | `D:293-296`, `D:346-350` | cosine; assignment by `argmax(V @ Cᵀ)`, distance defined as `1 − clip(V @ Cᵀ, −1, 1)` |
| 5 | K | `C:141`, `run_fixed253:139` | exactly 2 |
| 6 | first centroid | `D:268-278` | weighted mean vector (uniform weights), L2-renormalized for cosine, then the point **farthest from that mean** by `argmax` of cosine distance |
| 7 | second centroid | `D:280-290` | farthest-point: `argmax` over min-distance to already-chosen centroids, with chosen indices masked to `−1`; raises if no distinct centroid exists |
| 8 | assignment rule | `D:91`, `D:293-296` | `argmax` cosine similarity to the 2 centroids |
| 9 | centroid update | `D:94-100`, `D:325-343` | weighted mean of assigned vectors (uniform weights) |
| 10 | centroid renormalization | `D:340-341` | yes for cosine — each updated centroid is L2-renormalized |
| 11 | convergence | `D:103-106` | stop when labels are unchanged **or** `‖C_new − C_old‖_F ≤ tol` |
| 12 | max iterations | `C:141` / `run_fixed253:139` → `D:90` | 25 |
| 13 | tolerance | same | 1e-4 |
| 14 | empty clusters | `D:92-93`, `D:301-322`, `D:108-109` | if a cluster empties, the farthest point of the heaviest cluster is reassigned to it; a degenerate final state raises rather than silently returning |
| 15 | seeds / restarts | `D:48-119` | **none — the procedure is fully deterministic.** `seed=0` in the config is only used for `torch.manual_seed` / `np.random.seed` and for the `random` control's Gaussian features; it does not affect SAM clustering |
| 16 | output cluster map | `P:734` | `[64, 64]` int32; labels reindexed canonically by `lexsort` over centroid coordinates (`D:111`, `D:370-376`) |
| 17 | resize to image | `P:737-757`, called at `P:807` | `torch.nn.functional.interpolate(..., mode="nearest")` on the integer label map → `[256, 256]` int32 |
| 18 | cluster-label ordering | `D:370-376` | deterministic canonical reindexing by centroid lexsort; carries no semantic meaning |
| 19 | GT matching | `P:760-797`, `P:817-826` | both assignments scored; the one with the greater `(miou, ari)` tuple wins — permutation-invariant, ground truth used **only** for this matching and for scoring |
| 20 | mIoU / ARI | `M:222-249` | mIoU = mean of the two region IoUs; ARI over 4-state per-pixel labels {background, A-only, B-only, overlap}; the reported table value is the unweighted mean over the 253 images |

Faithful one-line rendering of the SAM2.1-small path:

```
SAM2.1-small  →  fpn_2 ∈ R^{256×64×64}  →  per-location L2 normalization
              →  deterministic cosine K=2 (farthest-point init, ≤25 Lloyd iters, tol 1e-4, no restarts)
              →  nearest-neighbour resize of the integer label map to image resolution
              →  permutation-invariant mIoU-then-ARI scoring
```

Note what this does **not** contain: no pooling, no PCA, no dimensionality reduction, no random
initialization, and no spatial resize of the SAM feature map.

---

## C. Current verified runner vs. the older pooled visualization path

The older path exists and is `scripts/feature_clustering/repro_figure_2.py` →
`Sam2FeatureClusterRunner` (`src/rwtd_sam3/models/sam2_feature_cluster_runner.py`).

| property | current verified Table-1 runner | older visualization path |
| --- | --- | --- |
| entry point | `run_fixed253_feature_controls.py` | `repro_figure_2.py` |
| model | `facebook/sam2.1-hiera-**small**` | `facebook/sam2-hiera-small` (**not** 2.1) — `repro_figure_2.py:35`, `sam2_runner.py:33` |
| adapter | `Sam2FrozenPyramidFeatureExtractor` | `Sam2FeatureClusterRunner` |
| feature tensor | `fpn_2` from the sorted predictor pyramid | `predictor.get_image_embedding()` / `_features["image_embed"]` (`sam2_feature_cluster_runner.py:201-214`) |
| tensor shape | `[256, 64, 64]` | `[256, 64, 64]` before pooling, `[256, 21, 21]` after 3×3/stride-3 pooling |
| pooling | **none** | `avg_pool2d`, kernel 3, stride 3, zero padding (`sam3_feature_cluster_coarse_to_fine_runner.py:23-24, 1086-1106`) |
| normalization | per-location L2 before clustering only | `_normalize_feature_map` before pooling and again after (`sam2_feature_cluster_runner.py:214, 250, 283`) |
| clustering | shared `deterministic_kmeans` | its own coarse-to-fine two-centroid loop (`coarsest_init_mode="pooled_avg_pool_coarse_only_sam2_backbone"`) |
| empty-cluster handling | explicit repair then hard failure on degeneracy (`D:301-322`) | handled inside the coarse-to-fine runner, different policy |
| flip averaging | none | a `flip_avg` variant averages features over image flips |
| output binding | **Table 1**, all 8 rows, verified above | `paper/figures/fig_feature_space_recovery.png`, appendix only |
| currently paper-valid? | **yes — this is the primary diagnostic** | **no** — appendix-only supporting figure |

The appendix caption already quarantines it correctly
(`paper/appendix.tex:38`: *"Supporting feature-clustering summary from earlier route-specific
bundles … These values are not substituted for the matched fixed-253 main result."*).
**No leak into Table 1 was found.** The risk the audit was asked to check for — the old path silently
supplying the main-paper feature visualization — does not exist in the current manuscript, because
the current Figure 1 contains no feature visualization at all (§D).

---

## D. Figure 1 provenance

Searched: `\includegraphics` across `paper/`, `git grep` for `fpn_2` / `image_embed` /
`frozen feature` / `proposal bank`, `find` for `*figure*`/`*fig1*`/`*overview*`, `reproduce_main.py`,
`results/RESULTS_MANIFEST.md`, `results/EXPERIMENT_LEDGER.md`, and the git history of every asset in
`paper/figures/`.

| item | finding |
| --- | --- |
| how the main body includes figures | `paper/main.tex:45` → `paper/sections/01_intro.tex:10` → `\input{figures/fig_recoverability_loci}` |
| current Figure 1 asset | `paper/figures/fig_recoverability_loci.tex` — **a LaTeX `tabularx` of two `\fbox`ed text `minipage`s** |
| raster/vector asset | **none.** There is **no `\includegraphics` anywhere in the main body** — the only ones in the whole manuscript are in `paper/appendix.tex` (lines 37, 44, 51, 65, 72, 93, 110, 122) |
| generator script | **none exists.** The figure is hand-written LaTeX prose in boxes |
| input image ID | **none** — the figure displays no image |
| feature artifact / proposal bank artifact / GT artifact / automatic-output artifact | **none** — the figure displays no data of any kind |
| was the top row generated by the current feature algorithm? | **not applicable — there is no top row and no feature visualization** |
| git history | introduced whole in `7a209d12` *"release: publish final ArchiTexture paper package"*; currently modified in the working tree |

So the question "did Figure 1 use the legacy pooled path?" resolves to: **no, because Figure 1 uses
no computational path at all.** It is a conceptual text diagram: two boxes reading
"Frozen-feature clustering" and "Proposal analysis", each with Frozen evidence / Question / Readout /
Role lines. It is exactly the "PowerPoint-style band" construction, and it shows the reader nothing
about the data.

---

## E. Verdict

```
FIGURE 1 USED A LEGACY/DIFFERENT FEATURE PATH AND MUST BE REGENERATED
```

with this precision, which the three permitted verdicts do not express on their own: the "different
path" is **no data path**. Figure 1's provenance is fully established — it is a hand-written LaTeX
text-box diagram with no generator, no asset and no computed content — so this is not the
`PROVENANCE CANNOT BE ESTABLISHED` case. It must be regenerated from the verified primary diagnostic,
and because no generator exists, one has to be written rather than modified.

---

## F. Manuscript-vs-implementation discrepancies found (flagged before any edit)

Per the instruction that the implementation wins and discrepancies must be flagged first:

1. **The Section 4 wording quoted in the task does not exist in this repository.** The task quotes
   *"we extract the frozen encoder's coarse spatial feature map, resize it by bilinear interpolation
   to a 64×64 grid…"*. The string `bilinear` does not appear anywhere under `paper/`. The working
   copy of `paper/sections/04_feature_space_recovery.tex` currently reads *"we extract a spatial
   feature grid, normalize every feature vector, apply deterministic cosine K=2 clustering, and
   resize the cluster assignment to the image grid… For sources whose native feature grids differ,
   features are aligned to the same 64×64 evaluation grid before the shared readout."* That is
   already close to correct and does **not** contain the misleading claim. It still needs the
   explicit tensor dimensions and an explicit statement that the alignment is a no-op for
   SAM2.1-small, but it is not the text described in the task.

2. **Algorithm 1 is not the feature algorithm.** `paper/tables/algorithm_box.tex` is titled
   *"recovered deployed RWTD proposal inference for image x"* — it is the **proposal** pipeline.
   There is no feature-clustering algorithm box in the manuscript. The instruction to make
   Algorithm 1 state `Input: fpn_2 ∈ R^{256×64×64}` cannot be applied to it without either
   replacing the proposal algorithm or adding a new box. **This needs an author decision** and is
   not something to guess at.

3. **Algorithm 1 step 2 states a wrong descriptor dimensionality.** It says *"Compute the 1084-D
   descriptor for each proposal"*. Measured from the instrumented deployed run: the descriptor is
   **572-D** = 60 handcrafted (`region_descriptor`) + 512 Swin-B encoder (`encode_regions`).
   The "10-D pair features" in the same line **is** correct (`ptd_learned.py:595-617`).

4. **Algorithm 1 step 3 misdescribes inference.** It says grouped candidates are scored *"with the
   16-D, 20-D and 26-D model bundles"* (v4 / v6 / v8). In the deployed inference path, `v4` and `v6`
   are constructed **only inside `_train_bundle`** (`run_texturesam2_acute_learned_rescue.py:1651-1652`,
   reached from line 1725) and are therefore **never executed at inference** when a pre-trained
   bundle is on disk — which is the deployed case. `v8.merge_components` is called, but its return
   value is discarded; it contributes only cached atom components used as *features*.

5. **Algorithm 1 step 4 misdescribes candidate construction.** It says *"Construct dense rescue
   candidates around the core"*. `_dense_candidate_bank` (line 871) builds candidates from the
   **proposal bank alone** — support-frequency thresholds at {0.10, 0.16, 0.24, 0.32, 0.42, 0.56,
   0.70} plus centrality top-k unions for k = 2…6 plus the full union — then merely *excludes* any
   candidate byte-equal to the core. The core does not seed them.

6. **Step 1's "precomputed learned core mask" is correct but under-stated.** The core is produced by
   a *separate* Stage-A program over a *different, sparser* proposal bank (~3.8 masks/image vs 38);
   its input bank is off-disk. The manuscript should say so, since it determines what can be
   reproduced.

Items 2–6 concern the proposal-side text and were verified against the instrumented deployed run
documented in `artifact/figure_campaign_round2/exact_pipeline/`.

## G. Environment blocker

**No LaTeX toolchain is installed in this environment** — `pdflatex`, `xelatex`, `lualatex`,
`latexmk` and `tectonic` are all absent. The requested "five clean PDF builds" cannot be performed
here. Manuscript source edits can be made and verified by diff, but no PDF can be produced or
compared until a TeX distribution is available.
