# Frozen FPN level and multiscale-fusion ablation

**Verdict: `FPN_2 CLEARLY BEST`**

**FPN ABLATION SCIENTIFICALLY CLOSED: YES**

This report answers one predeclared reviewer question: *why `fpn_2`?* Is the primary
frozen-feature result specific to that pyramid level, or can finer levels / multiscale
fusion do better? It is an ablation only. No manuscript file, table, figure, or locked
primary prediction was modified.

---

## Source binding

| Item | Value |
| --- | --- |
| Repository commit (pre-ablation) | `54a8e2bd803a4dd49b0b67b920f7db1ded6286bd` |
| Canonical runner of the primary result | `scripts/feature_clustering/run_published_protocol_reimplementation.py` (its `native` arm) |
| ID-manifest producer | `scripts/feature_clustering/run_fixed253_feature_controls.py` |
| Ablation runner (new) | `scripts/feature_clustering/run_fpn_level_ablation.py` |
| Inventory probe (new) | `scripts/feature_clustering/fpn_inventory_probe.py` |
| Figure builder (new) | `scripts/feature_clustering/build_fpn_ablation_figure.py` |
| Model ID | `facebook/sam2.1-hiera-small` |
| Adapter | `Sam2FrozenPyramidFeatureExtractor` (`rwtd_sam3.models.frozen_sam_pyramid_extractor`) |
| Feature source | `sam2_predictor_features(image_embed+high_res_feats)` |
| Checkpoint state | HF snapshot `ee5bba1d82bb8749febdf90f45e84b687142ba03`, `sam2.1_hiera_small.pt` sha256 `6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38` |
| Runtime | torch 2.7.0+cu118, Python 3.10.12, NVIDIA RTX A5000, device `cuda` |
| RWTD manifest | `outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv`, 253 unique IDs, `datasets/RWTD`, `split=all` |
| Evaluator | `evaluate_probe_partition` — nearest-neighbour upscale + permutation-invariant mIoU-then-ARI |
| Clustering | `deterministic_kmeans`, K=2, cosine, farthest-point init, `max_iter=25`, `tol=1e-4`, `seed=0` |
| Primary `fpn_2` artifact | `results/feature_protocol_recovery/native_grid_per_image.csv` (253 rows) |
| Paired statistics | `_bootstrap`, 10,000 resamples, `default_rng(0)` — same implementation as the canonical published-protocol runner |

### Correction to the assumed runner path

The task brief expected the canonical runner to be
`scripts/feature_clustering/run_fixed253_feature_controls.py`. Verification shows that
script produces the **253-ID manifest**, not the primary metric. The
`0.890140 / 0.809959` artifact is produced by the `native` arm of
`run_published_protocol_reimplementation.py`, which consumes that manifest. The ablation
is bound to both: the same manifest file, and per-image equality against the same locked
CSV.

### Purge state (fail-closed checks 19)

Median filtering, average pooling, and flip averaging are all absent from the primary
path (`FrozenSource.extract` for `sam2.1-small`: bilinear-to-64×64 → channel L2 → cosine
K=2). `run_median_filtered_native_probe.py` is deleted in the working tree. Every arm in
this ablation excludes median filtering, average pooling, flip averaging, PCA, learned
projection, learned fusion weights, weight sweeps, mask post-processing, morphology, CRF,
and boundary refinement.

---

## A. FPN inventory

Measured, not assumed — `results/feature_protocol_recovery/fpn_ablation/fpn_inventory.json`.
The adapter returns exactly three levels.

| Key | C | H | W | Spatial vectors | Native stride vs 1024-px encoder input | Predictor alias | Used in primary? |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `fpn_0` | 32 | 256 | 256 | 65,536 | 4 | `high_res_feats[0]` | No |
| `fpn_1` | 64 | 128 | 128 | 16,384 | 8 | `high_res_feats[1]` | No |
| `fpn_2` | 256 | 64 | 64 | 4,096 | 16 | `image_embed` | **Yes** |

Confirmed facts:

- `fpn_2` **is** bit-identical to the predictor's `image_embed` on every probe image
  (`np.array_equal`, exact).
- Shapes are stable across all 253 evaluation images (`shapes_stable_across_all_253`:
  all `true`).
- A repeat forward pass on the same image reproduces all three tensors with identical
  SHA-256 — the frozen features are deterministic.
- **Channel dimensionality differs across levels (32 / 64 / 256).**

Level ordering is assigned by the adapter by sorting on `H*W` descending, so the names are
derived from measured spatial extent, not hard-coded. `fpn_2` is genuinely the
lowest-resolution returned level.

### On the word "coarse" (section 13)

`fpn_2` is the lowest-resolution output of the returned hierarchy, so "coarsest" is
factually correct. But it is misleading as an *explanation*: `fpn_2` is also by far the
**widest** level (256 channels vs 64 and 32), and it is the post-neck embedding the SAM-2
mask decoder actually consumes. The evidence below shows the advantage is not a
resolution effect, so attributing it to coarseness inverts the causal story. Paper-facing
prose should say *"the selected frozen pyramid level"* plus its exact scale
(256-channel, 64×64, stride 16), and should not lean on "coarsest" as the reason.

---

## B. Native-grid single-level results (Experiment A)

Each level clustered on its own naturally exposed grid, no spatial resize.

| Arm | Level | Grid | C | Vectors | mIoU | 95% CI | ARI | 95% CI |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| A0 | `fpn_0` | 256×256 | 32 | 65,536 | 0.477553 | [0.457795, 0.498003] | 0.155221 | [0.127661, 0.183999] |
| A1 | `fpn_1` | 128×128 | 64 | 16,384 | 0.564130 | [0.540830, 0.588158] | 0.273711 | [0.238447, 0.310057] |
| A2 | `fpn_2` | 64×64 | 256 | 4,096 | **0.890140** | [0.871455, 0.907564] | **0.809959** | [0.779511, 0.838357] |

Runtime: 166.3 s total for all 11 arms × 253 images (one forward pass per image).

---

## C. Matched-64 single-level results (Experiment B)

Each level bilinearly aligned to 64×64 (`F.interpolate`, `align_corners=False` — the
canonical matched-control convention already used by `FrozenSource.extract`), then the
identical readout.

| Arm | Level | Grid | C | mIoU | 95% CI | ARI | 95% CI |
| --- | --- | --- | ---: | ---: | --- | ---: | --- |
| B0 | `fpn_0` → 64×64 | 64×64 | 32 | 0.571917 | [0.546650, 0.596855] | 0.290754 | [0.252954, 0.328490] |
| B1 | `fpn_1` → 64×64 | 64×64 | 64 | 0.677250 | [0.651614, 0.702536] | 0.447681 | [0.407489, 0.487988] |
| B2 | `fpn_2` (no-op) | 64×64 | 256 | **0.890140** | [0.871455, 0.907564] | **0.809959** | [0.779511, 0.838357] |

### B2 ≡ locked primary (fail-closed check 2)

- Aggregate mIoU `0.8901402499115835` → **0.890140** ✓
- Aggregate ARI `0.809958864110315` → **0.809959** ✓
- **Per-image exact equality** against `native_grid_per_image.csv` was asserted inside the
  run loop for all 253 images with zero tolerance; the run completed without tripping.

`max|A2 − B2|` over per-image mIoU is exactly `0.0`. A2 and B2 are therefore not two
independent measurements: since `fpn_2` is natively 64×64, the "matched" resample is a
true no-op and the two arms are the same computation. This is reported rather than
presented as corroboration.

---

## D. Feature-concatenation fusion (Experiment C)

Each level aligned to 64×64, L2-normalized independently per location, then channel
concatenation, then one final per-location L2.

**Verified from code:** the canonical cosine k-means L2-normalizes its rows internally
(`deterministic_clustering.py:86`, `working = l2_normalize_rows(data) if metric ==
"cosine"`). The final post-concat L2 is therefore *mathematically inert* with respect to
clustering. It is applied for protocol explicitness only. The per-level normalization
*before* concatenation is the substantive step — it is what gives each level equal norm
contribution independent of raw feature magnitude.

| Arm | Representation | C | mIoU | 95% CI | ARI | 95% CI |
| --- | --- | ---: | ---: | --- | ---: | --- |
| C01 | concat(`fpn_0`, `fpn_1`) | 96 | 0.680030 | [0.651488, 0.707967] | 0.461852 | [0.417169, 0.506410] |
| C02 | concat(`fpn_0`, `fpn_2`) | 288 | 0.798460 | [0.771555, 0.824749] | 0.657307 | [0.614393, 0.699153] |
| C12 | concat(`fpn_1`, `fpn_2`) | 320 | 0.879622 | [0.860015, 0.897628] | 0.790737 | [0.758484, 0.820115] |
| C012 | concat(`fpn_0`, `fpn_1`, `fpn_2`) | 352 | 0.825654 | [0.800902, 0.850070] | 0.702507 | [0.663162, 0.741647] |

No concatenation arm exceeds `fpn_2` alone. Adding `fpn_0` is actively destructive
(C12 → C012 costs 0.054 mIoU).

---

## E. Equal-weight vector fusion (Experiment D)

**NOT APPLICABLE.**

Per section 6, the precondition was checked first: the aligned FPN tensors do **not**
share a channel dimensionality (32 / 64 / 256), and the adapter does not expose them in a
common FPN embedding dimensionality. Elementwise equal-weight vector addition
`normalize(norm(fpn_i) + norm(fpn_j))` is undefined without a learned projection, which
the protocol explicitly forbids. Experiment D was skipped entirely rather than enabled by
introducing a projection.

---

## F. Late consensus (Experiment E)

`E012`: matched-grid `B0`/`B1`/`B2` predictions; `fpn_2` fixed as the reference labeling;
`fpn_0`/`fpn_1` permuted to maximum pixel agreement with the `fpn_2` prediction (no GT
used); pixelwise majority vote; `fpn_2` as the fixed tie-breaker.

| Arm | mIoU | 95% CI | ARI | 95% CI |
| --- | ---: | --- | ---: | --- |
| E012 | 0.804040 | [0.783476, 0.823157] | 0.652569 | [0.618562, 0.684761] |

With three binary voters no tie is structurally reachable, so the tie-break rule never
fired. Degenerate (single-label) consensus fallbacks: **0**. Late consensus is clearly
worse than `fpn_2` alone — two weak voters outvote the strong one.

---

## G. Paired statistics vs `fpn_2`

Paired per-image differences, 10,000 bootstrap resamples, `default_rng(0)`.
Full table: `results/feature_protocol_recovery/fpn_ablation/paired_statistics.csv`.

| Comparison | Δ mIoU | 95% CI | Δ ARI | 95% CI | helped | hurt | tied | Supported improvement |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| `fpn_0` native − `fpn_2` | −0.412587 | [−0.437025, −0.388213] | −0.654738 | [−0.692217, −0.616895] | 10 | 243 | 0 | No |
| `fpn_1` native − `fpn_2` | −0.326010 | [−0.351420, −0.300194] | −0.536248 | [−0.575915, −0.495763] | 17 | 236 | 0 | No |
| `fpn_2` native − `fpn_2` | +0.000000 | [+0.000000, +0.000000] | +0.000000 | [+0.000000, +0.000000] | 0 | 0 | 253 | — |
| `fpn_0` matched − `fpn_2` | −0.318223 | [−0.345530, −0.291158] | −0.519205 | [−0.561820, −0.476451] | 12 | 241 | 0 | No |
| `fpn_1` matched − `fpn_2` | −0.212890 | [−0.237504, −0.187244] | −0.362278 | [−0.401725, −0.321284] | 29 | 224 | 0 | No |
| C01 − `fpn_2` | −0.210110 | [−0.238157, −0.182021] | −0.348107 | [−0.392347, −0.303583] | 34 | 219 | 0 | No |
| C02 − `fpn_2` | −0.091680 | [−0.115955, −0.067852] | −0.152652 | [−0.191699, −0.114633] | 58 | 195 | 0 | No |
| **C12 − `fpn_2`** | **−0.010518** | **[−0.026405, +0.005306]** | −0.019222 | [−0.044863, +0.006687] | **92** | **161** | **0** | **No** |
| C012 − `fpn_2` | −0.064487 | [−0.086287, −0.042447] | −0.107452 | [−0.142262, −0.072014] | 64 | 189 | 0 | No |
| E012 − `fpn_2` | −0.086100 | [−0.099912, −0.072150] | −0.157390 | [−0.182057, −0.132799] | 36 | 217 | 0 | No |

D* rows: not run — see section E.

The strongest competing arm is **C12** (`concat(fpn_1, fpn_2)`), and it is the only arm
whose CI touches zero. Its point estimate is negative on both metrics, its CI straddles
zero, and it loses on 161 of 253 images versus 92 wins. That is a null result, not an
improvement — and it is the arm that carries `fpn_2` inside it.

---

## H. Qualitative cases

`results/feature_protocol_recovery/fpn_ablation/fpn_ablation_qualitative_panel.png`
(manifest: `qualitative_manifest.json`). Cases chosen by deterministic argmax/argmin over
matched-64 per-image mIoU — no hand picking. Columns: Input, GT, `fpn_0`, `fpn_1`,
`fpn_2`, best predeclared fusion (C12). Overlay styling is the locked native visualizer's
(`label_rgb` red/blue + white boundary, 0.4/0.6 blend).

| Case | Criterion | ID | `fpn_0` | `fpn_1` | `fpn_2` | C12 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | largest `fpn_2` − `fpn_0` gain | 436 | 0.307 | 0.389 | 0.977 | 0.977 |
| B | largest `fpn_0` − `fpn_2` gain | 319 | 0.904 | 0.728 | 0.531 | 0.979 |
| C | largest C12 − `fpn_2` gain | 265 | 0.408 | 0.291 | 0.287 | 0.953 |
| D | near-identical across levels | 448 | 0.959 | 0.960 | 0.958 | 0.969 |

Reading: in cases A and C the fine levels produce speckled, high-frequency partitions that
fragment the object — they cluster local micro-texture rather than the texture *region*.
Case B is the honest counterexample: on the moth crop `fpn_0` recovers the partition that
`fpn_2` misses, which is why the helped/hurt count for `fpn_0` is 12/241 and not 0/253.
Case D shows the levels converge when the partition is spatially large and unambiguous.

---

## I. Scientific conclusion

**Why is `fpn_2` the primary layer?** Because it is the strongest single frozen pyramid
level by a wide, statistically supported margin, and that advantage is not explained by
spatial resolution.

The layer ordering `fpn_2 > fpn_1 > fpn_0` holds identically under **both** comparisons:

- Native grid: 0.890 > 0.564 > 0.478
- Matched 64×64: 0.890 > 0.677 > 0.572

This is the strong evidential case described in section 12. Resolution matching does move
the fine levels — `fpn_0` gains +0.094 mIoU and `fpn_1` gains +0.113 when downsampled to
64×64, because coarsening suppresses the speckle visible in the qualitative panel — but it
moves them nowhere near `fpn_2`. Finer spatial sampling is not merely unhelpful here; it
is actively harmful to this readout, and controlling for it *narrows* rather than reverses
the gap. The ordering survives both tests, so the choice reflects representation content,
not grid density.

No predeclared fusion improves on `fpn_2`. The best of them (C12) is statistically
indistinguishable from `fpn_2` alone while costing 25% more channels, and every fusion
involving `fpn_0` is significantly worse. Late consensus is significantly worse.

**Verdict: `FPN_2 CLEARLY BEST`** — `fpn_2` is the strongest single level; its advantage
is supported by paired bootstrap under both grid conventions; no competitor credibly
exceeds it; and no predeclared fusion gives a supported improvement.

---

## Summary table

| Representation | Grid | Fusion | mIoU | ARI | ΔmIoU vs `fpn_2` | 95% CI |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `fpn_0` | native 256×256 | — | 0.4776 | 0.1552 | −0.4126 | [−0.4370, −0.3882] |
| `fpn_1` | native 128×128 | — | 0.5641 | 0.2737 | −0.3260 | [−0.3514, −0.3002] |
| **`fpn_2`** | **native 64×64** | — | **0.8901** | **0.8100** | — | — |
| `fpn_0` | 64×64 | — | 0.5719 | 0.2908 | −0.3182 | [−0.3455, −0.2912] |
| `fpn_1` | 64×64 | — | 0.6773 | 0.4477 | −0.2129 | [−0.2375, −0.1872] |
| `fpn_0` + `fpn_1` | 64×64 | concat | 0.6800 | 0.4619 | −0.2101 | [−0.2382, −0.1820] |
| `fpn_0` + `fpn_2` | 64×64 | concat | 0.7985 | 0.6573 | −0.0917 | [−0.1160, −0.0679] |
| `fpn_1` + `fpn_2` | 64×64 | concat | 0.8796 | 0.7907 | −0.0105 | [−0.0264, +0.0053] |
| all FPNs | 64×64 | concat | 0.8257 | 0.7025 | −0.0645 | [−0.0863, −0.0424] |
| all FPNs | 64×64 | consensus | 0.8040 | 0.6526 | −0.0861 | [−0.0999, −0.0722] |

`fpn_2` is bolded as the locked primary reference arm, not as a claimed winner.

---

## Recommended paper wording (section 21 — not yet implemented)

The evidence supports every clause of the strong form:

> Among the frozen pyramid levels, `fpn_2` gives the strongest single-level diagnostic
> under both native-grid and resolution-matched comparisons; simple pairwise and
> three-level fusion does not improve it.

Clause-by-clause: strongest single level under native grid ✓ (0.890 vs 0.564/0.478);
under resolution-matched comparison ✓ (0.890 vs 0.677/0.572); pairwise fusion does not
improve ✓ (best C12 Δ = −0.011, CI straddles zero); three-level fusion does not improve ✓
(C012 Δ = −0.064, CI excludes zero).

One wording caution: do not justify the choice by calling the level "coarse." The
ablation shows the opposite mechanism — coarseness is what the *fine* levels gain from
when downsampled, and they still lose. Prefer *"the selected frozen pyramid level
(256-channel, 64×64, stride 16)"*.

Suggested placement: the summary table and the paired-statistics column belong in the
supplement; one or two sentences of the wording above belong in the main text where the
layer choice is currently asserted without support.

---

## Artifacts

Result directory: `results/feature_protocol_recovery/fpn_ablation/`

```
fpn_inventory.json                     measured pyramid audit + determinism check
ablation_summary.json                  all arms, verification block, paired stats
single_native_per_image.csv            A0/A1/A2, 253 rows each
single_native_summary.csv
single_matched64_per_image.csv         B0/B1/B2
single_matched64_summary.csv
concat_per_image.csv                   C01/C02/C12/C012
concat_summary.csv
late_consensus_per_image.csv           E012
late_consensus_summary.csv
paired_statistics.csv                  all 10 comparisons vs fpn_2
qualitative_manifest.json              deterministic case selection + label hashes
fpn_ablation_qualitative_panel.png     4x6 ablation figure
label_maps/label_maps_64_and_native.npz  all cluster label maps, 11 arms x 253 images
```

`average_fusion_per_image.csv` / `average_fusion_summary.csv` are intentionally absent —
Experiment D is NOT APPLICABLE (section E).

Every per-image CSV carries a `label_sha256` column, and the `.npz` stores every cluster
label map, so the qualitative figure regenerates from recorded state without a new forward
pass.
