# `fpn_2` provenance audit

**Question.** Can the paper state that `fpn_2` was fixed as the primary feature representation
independently of RWTD?

**Verdict.**

| Sub-question | Status |
| --- | --- |
| Was `fpn_2` already locked before the **August 2026 WACV level ablation**? | **VERIFIED YES** |
| Was `fpn_2` selected **independently of RWTD**? | **VERIFIED NO** |

The level choice predates the WACV ablation by about 4.7 months, but the earliest retained evidence of
that choice **is itself an RWTD-evaluated level comparison**. The paper must not claim independent
a-priori feature-level selection.

---

## A. Architectural fact

Measured, not assumed, by `scripts/feature_clustering/fpn_inventory_probe.py` and re-verified by
`run_fpn_level_ablation.py --verify-existing`:

| Key | Shape `[C,H,W]` | Stride | Predictor alias |
| --- | --- | ---: | --- |
| `fpn_0` | `[32, 256, 256]` | 4 | `high_res_feats[0]` |
| `fpn_1` | `[64, 128, 128]` | 8 | `high_res_feats[1]` |
| `fpn_2` | `[256, 64, 64]` | 16 | `image_embed` |

- `fpn_2` **is** the 256x64x64 representation. **VERIFIED.**
- `fpn_2` **is** the decoder-facing `image_embed` that the SAM-2 mask decoder consumes, and the
  identity is **bit-exact** (`np.array_equal(pyramid["fpn_2"], raw["image_embed"][0])` is `True`).
  **VERIFIED.**
- **No resizing occurs in the canonical feature route.** The shared cross-source code path applies
  `F.interpolate(..., size=(64,64), mode="bilinear", align_corners=False)` for uniformity across
  representations, but for SAM2.1-small the source grid is already 64x64, so this is bit-exactly the
  identity. Confirmed numerically: `max|A2 - B2| = 0.0` exactly over all 253 images
  (`artifact/results/fpn_ablation/resolution_control_summary.md`). **VERIFIED.**
- The names are **derived from measured spatial extent**, not hard-coded: `extract_sam_pyramid` in
  `scripts/feature_clustering/src/rwtd_sam3/models/frozen_sam_pyramid_extractor.py` sorts levels by
  `H*W` descending and assigns `fpn_2` to the coarsest. So `fpn_2` is a positional name, and the
  paper should give the shape alongside it.

## B. Chronology

| Date | Evidence | What it shows |
| --- | --- | --- |
| **2026-03-25** | `research-site/site/experiments/sam3-stage2-coarse-vs-fine-probe/` — `manifest.yaml`, `training_data.json`, `assets/tables/summary_table.csv`, and per-variant `repro/*/config.json` | **Earliest retained evidence of an FPN-level choice.** A 7-run Stage-2 scale study that compares `fpn_2_only`, `fpn_1_only`, `fpn_0_only_aligned`, `fpn_0_only_native` and three fusion variants. Concludes `fpn_2` is the "Strongest single scale". |
| 2026-03-26 | `research-site/.../sam2-vs-sam3-frozen-feature-clustering/` | SAM2-vs-SAM3 frozen-feature clustering report; carries the choice forward to SAM2 |
| **2026-04-17** | commit `7a209d12` "release: publish final ArchiTexture paper package" | Earliest occurrence of the literal string `fpn_2` **in git**, in `scripts/build_appendix_assets.py`, which plots the four run IDs `fpn_2_only`, `fpn_1_only`, `fpn_0_only_aligned`, `fpn_0_only_native` from the March study |
| 2026-05-23 | commit `845ab463` "release: publish reproducibility package" | `frozen_sam_pyramid_extractor.py` and `experiment_registry.py` first added; the default registered experiment is `feature_cluster_coarse_to_fine_global_pooled_init_coarse_only` — i.e. the coarsest level is already the locked default |
| **2026-08-14** | commit `cd24e655` "Complete frozen FPN level and fusion ablation" | The WACV level+fusion ablation runs for the first time |

**Answer: `fpn_2` was the locked primary representation roughly 4.7 months before the WACV level
ablation results existed.** The August ablation confirmed a pre-existing choice; it did not make it.

Chronology rests on git commit dates and on dated experiment manifests, not on filesystem mtimes.

## C. Selection rationale

The 2026-03-25 study's own configs (`repro/fpn_2_only/config.json`) record:

```json
"dataset_id": "aviadcohz/RWTD",  "model_id": "facebook/sam3",
"run_kind": "train",  "train_split": "train",  "eval_split": "test",
"num_epochs": 5,  "learning_rate": 0.001,  "seed": 0,
"feature_source": "backbone_fpn",  "kmeans_num_clusters": 2,  "kmeans_metric": "cosine"
```

and `manifest.yaml` records `dataset_id: "aviadcohz/RWTD"`, `split: "test"`, `sample_count: 227`.

Its archived result table (`assets/tables/summary_table.csv`):

| rank | run | mIoU | ARI | archived note |
| ---: | --- | ---: | ---: | --- |
| 1 | `learned_global_gates_coarse_plus_next_finer` | 0.9124 | 0.8452 | "Best overall." |
| 2 | `fixed_uniform_gates_all_scales` | 0.9083 | 0.8381 | |
| 3 | `learned_global_gates_all_scales` | 0.9042 | 0.8303 | |
| 4 | `fpn_2_only` | 0.9032 | 0.8286 | **"Strongest single scale."** |
| 5 | `fpn_1_only` | 0.8212 | 0.6779 | |
| 6 | `fpn_0_only_aligned` | 0.7326 | 0.5311 | |
| 7 | `fpn_0_only_native` | 0.6545 | 0.4055 | "Worst control." |

So the rationale is **a combination of two things, both recoverable**:

1. **Exploratory RWTD performance.** The level was compared on RWTD and picked as the best single
   scale. This is decisive for the audit question: RWTD **was** used to choose the feature level.
2. **Canonical decoder-facing embedding.** `fpn_2` is bit-exactly `image_embed`, the tensor SAM-2's
   own mask decoder consumes. This is an architecture fact independent of any dataset.

Prior code convention is a *consequence* of (1), not a separate reason: the registry default
`..._coarse_only` was written after the March study.

Two caveats that make the RWTD dependence **weaker than it looks**, and which the writer may state:

- The March study used **SAM3**, not SAM2.1-small, and a **trained** probe (a 1x1 projection plus
  learned scale gates, 5 epochs, lr 1e-3) on an RWTD train split. The WACV primary uses SAM2.1-small
  and a **training-free** readout. The level ordering transferred, but the study is not the WACV
  protocol.
- On the March study's own numbers `fpn_2_only` ranked **4th of 7**, behind three fusion variants.
  Had that study alone driven the choice, a fusion variant would have been selected. The WACV
  ablation later found no fusion beats `fpn_2` under the training-free readout.

### Residual contamination note

The March probe trained on an RWTD `train` split and evaluated on an RWTD `test` split of 227 images.
The WACV primary evaluates on fixed-253, which is a different and larger slice of the same 256-image
Kaust256 release. I could not establish that fixed-253 excludes the March training images, and the
March split membership is not retained in this repository. Treat any RWTD train/test separation from
that era as **not auditable**.

## Exact safe paper sentence

> We use the coarsest frozen SAM2.1-small pyramid level, a 256-channel 64x64 map at stride 16, which
> is bit-exactly the `image_embed` tensor the SAM-2 mask decoder consumes and therefore requires no
> spatial resampling. This level was fixed early in the project on the basis of exploratory RWTD
> comparisons; the ablation in Section~X was run afterwards, on the final protocol, and confirms that
> no finer level and no simple multiscale fusion improves on it.

## Exact unsafe sentence

> ~~We selected `fpn_2` a priori on architectural grounds, independently of RWTD, and the level
> ablation provides an unbiased confirmation.~~

The second clause is false: RWTD was used to compare levels on 2026-03-25, so the August ablation is a
confirmation on the same benchmark that motivated the choice, not an independent one.

Also unsafe:

- ~~"`fpn_2` was chosen because coarse resolution suits texture"~~ — the ablation shows coarsening is
  what the *finer* levels gain from, and they still lose by 0.21-0.32 mIoU.
- ~~"the coarsest level"~~ used as an explanation rather than a description. State the shape.
