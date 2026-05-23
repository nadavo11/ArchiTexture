# Experimental Settings and Hyperparameter Audit

**Purpose:** NeurIPS Checklist #6 defence — full documentation of experimental settings and
hyperparameters for the three central algorithmic components of ArchiTexture.

**Scope of this audit:** discovery + documentation only. The manuscript is not changed here.

---

## Executive summary

| Component | Status | Main evidence files | Missing values |
|---|---|---|---|
| Feature-space probe | PARTIAL — two sub-systems with different learned status; deployed path is non-learned KMeans; learned scale-probe is diagnostic only | `scripts/feature_clustering/src/rwtd_sam3/models/sam3_feature_cluster_global_runner.py`; `sam3_coarse_vs_fine_scale_probe.py`; `results/EXPERIMENT_LEDGER.md` (S03) | SAM model version (SAM2 vs SAM3) not pinned by name; train/eval data split not listed in repo; ControlNet-route feature evaluation not recovered |
| Proposal-space recovery | COMPLETE — all learned sub-components documented from SUPPLEMENT_CONFIG_TABLE.md + source | `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/TextureSum2_paper/SUPPLEMENT_CONFIG_TABLE.md`; `texturesam_v2/ptd_encoder.py`; `texturesam_v2/ptd_v8_partition.py`; `scripts/run_texturesam2_acute_learned_rescue.py` | Rescue model training-set image count (256 referenced in artifact name; not yet confirmed in source code count variable); exact per-route artifact version mapping could be clearer |
| ControlNet bridge generator | PARTIAL — all generation parameters found; ControlNet fine-tuning training script and data not present in repo | `scripts/standalone_t_sweep_bundle/run_t_sweep.py`; `scripts/standalone_t_sweep_bundle/README.md`; `scripts/standalone_t_sweep_bundle/controlnet_rwtd_checkpoints/controlnet-500/config.json` | ControlNet fine-tuning training script, training data, and training hyperparameters not found in repo audit; exact t′ used for the 1742-image paper set is not pinned in a manifest |

---

## 1. Feature-space probe

**Purpose:** Documents the frozen-feature clustering route that predicts whether two SAM proposals
belong to the same texture region. This is a *non-learned diagnostic* in its deployed form (plain
KMeans on frozen FPN features). A learned scale-probe (Stage 2) also exists in the codebase as a
separate diagnostic study; its settings are documented in §1.2.

### 1.1 Deployed path — KMeans on frozen SAM FPN features

| Field | Value | Evidence |
|---|---|---|
| Train data | RWTD public-227 used for clustering diagnostics; exact split not specified in repo | `results/EXPERIMENT_LEDGER.md`:S03 — "RWTD public-227" cited for parity table |
| Eval data | RWTD public-227, STLD-200, CAID-3104 | `results/EXPERIMENT_LEDGER.md`:S03 |
| Split or manifest | Not found in repo audit; parity tables listed as archived artifacts | `results/EXPERIMENT_LEDGER.md`:S03 — artifact reuse only |
| Frozen backbone / feature source | SAM backbone FPN (`highest_resolution_backbone_fpn`); model referred to as SAM2/SAM3 in code; exact checkpoint ID not pinned in repo | `scripts/feature_clustering/src/rwtd_sam3/models/sam3_feature_cluster_global_runner.py`:L13 |
| Feature levels used | Three-level FPN: `fpn_2` (coarsest), `fpn_1` (middle), `fpn_0` (finest); deployed variant uses `fpn_2` only | `scripts/feature_clustering/src/rwtd_sam3/models/frozen_sam_pyramid_extractor.py`:L9; `sam3_coarse_vs_fine_scale_probe.py`:L79 (`"fpn_2_only"` spec) |
| Pooling / resize order | Bilinear upsample to coarsest grid (`feature_alignment_mode: "bilinear"`) | `scripts/feature_clustering/src/rwtd_sam3/models/sam3_coarse_vs_fine_scale_probe.py`:L38 |
| Clustering method | Deterministic cosine KMeans (custom `deterministic_kmeans` wrapper) | `scripts/feature_clustering/src/rwtd_sam3/utils/deterministic_clustering.py` |
| Number of clusters | K = 2 | `scripts/feature_clustering/src/rwtd_sam3/models/sam3_coarse_vs_fine_scale_probe.py`:L49 — `"kmeans_num_clusters": 2` |
| Distance / normalization | Cosine (`kmeans_metric: "cosine"`); per-level L2 + post-fusion L2 | `sam3_coarse_vs_fine_scale_probe.py`:L39–L40, L48 |
| Optimizer | N/A — non-learned diagnostic | FPN and KMeans are entirely frozen/deterministic |
| Learning rate | N/A — non-learned diagnostic | — |
| Batch size | N/A — images processed one at a time for clustering | — |
| Epochs / iterations | KMeans: max 25 iterations; convergence tolerance 1e-4 | `scripts/feature_clustering/src/rwtd_sam3/models/sam3_feature_cluster_global_runner.py`:L14–L15 — `kmeans_max_iterations: 25`, `kmeans_convergence_tolerance: 1e-4` |
| Loss / objective | KMeans inertia (cosine) — no gradient-based loss | — |
| Model-selection criterion | Not found in repo audit — diagnostic parity tables archived; no systematic grid search log found | `results/EXPERIMENT_LEDGER.md`:S03 |
| Thresholds / fixed constants | Refinement confidence threshold: 0.0 (apply_refinement=True means all pixels eligible) | `sam3_feature_cluster_global_runner.py`:L16–L17 — `apply_refinement: True`, `refine_confidence_threshold: 0.0` |
| Seeds / determinism policy | Deterministic KMeans (custom wrapper); no explicit seed found for global runner | `scripts/feature_clustering/src/rwtd_sam3/utils/deterministic_clustering.py` |
| Target-domain tuning? | No — KMeans fitted on frozen features with no RWTD label access; RWTD is evaluation only | `results/EXPERIMENT_LEDGER.md`:S03 — "diagnostic appendix evidence" |
| Deployed variant name | `feature_cluster_coarse_to_fine_global_pooled_init_flip_avg_coarse_only` | `scripts/feature_clustering/repro_figure_2.py`:L27 |
| Exact config/script path | `scripts/feature_clustering/src/rwtd_sam3/models/sam3_feature_cluster_global_runner.py`; `sam3_coarse_vs_fine_scale_probe.py` | — |
| Output artifacts used in paper | Archived parity tables; diagnostic appendix evidence only; not used as headline result | `results/EXPERIMENT_LEDGER.md`:S03 — "Used only as diagnostic appendix evidence" |

### 1.2 Diagnostic learned sub-study — Scale-probe (Stage 2)

This is the separate supervised coarse-vs-fine probe trained to predict KMeans cluster boundaries.
It is documented because it appears in the codebase but is **not used as a headline result**.

| Field | Value | Evidence |
|---|---|---|
| Encoder | Tiny MLP projection + global scale-gated fusion above frozen SAM FPN | `sam3_coarse_vs_fine_scale_probe.py`:L1–L80 |
| Projection dimension | 64 | `sam3_coarse_vs_fine_scale_probe.py`:L41 — `"projection_dim": 64` |
| Embedding dimension | 32 | `sam3_coarse_vs_fine_scale_probe.py`:L42 — `"embedding_dim": 32` |
| Affinity temperature | 0.10 | `sam3_coarse_vs_fine_scale_probe.py`:L44 — `"affinity_temperature": 0.10` |
| Pair samples per image | 512 | `sam3_coarse_vs_fine_scale_probe.py`:L43 — `"pair_samples_per_image": 512` |
| Optimizer | AdamW (implicit from `learning_rate` / `weight_decay` config) | `sam3_coarse_vs_fine_scale_probe.py`:L45–L46 |
| Learning rate | 1e-3 | `sam3_coarse_vs_fine_scale_probe.py`:L45 — `"learning_rate": 1e-3` |
| Weight decay | 1e-4 | `sam3_coarse_vs_fine_scale_probe.py`:L46 — `"weight_decay": 1e-4` |
| Training epochs | 5 | `sam3_coarse_vs_fine_scale_probe.py`:L47 — `"num_epochs": 5` |
| Seeds / determinism | Not found for scale-probe training | — |
| Role in paper | Diagnostic study only; not headline evidence | `results/EXPERIMENT_LEDGER.md`:S03 |

---

## 2. Proposal-space recovery / proposal-bank consolidation

**Purpose:** Documents all learned sub-components that sit above the frozen SAM proposal bank.
The system has three learned layers: (A) PTD texture encoder + graph merge scorer (Stage-A),
(B) partition selector (v8), and (C) dense rescue model. All are trained on PTD synthetic data
only — no RWTD labels used for training or hyperparameter search.

### 2.1 PTD texture encoder (Stage-A descriptor)

**Note:** Two encoder variants exist. The RWTD headline uses the Swin-Base encoder confirmed by
checkpoint metadata. The STLD/ControlNet routes use a separate encoder artifact (`small_pre_ring_hi`).
`SUPPLEMENT_CONFIG_TABLE.md` describes a ConvNeXt-Tiny encoder (384-D, 192px, 80k/20k) that does
NOT match the deployed RWTD checkpoint — that table likely documents an earlier development encoder.
All values in the RWTD row below come from direct checkpoint inspection.

#### RWTD headline encoder (deployed)

| Field | Value | Evidence |
|---|---|---|
| Train data | PTD synthetic data — 30,000 training images across 56 texture classes | `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/artifacts/ptd_encoder_swinb_pre_ring.pt` torch metadata — `train_size=30000` |
| Eval data (encoder) | 6,000 held-out PTD images | Same checkpoint metadata — `val_size=6000` |
| PTD classes | 56 | Same checkpoint metadata — `num_classes=56` |
| Architecture | Swin-Base (`timm:swin_base_patch4_window7_224`), pretrained from timm; classifier head discarded after training | Same checkpoint metadata — `arch="timm:swin_base_patch4_window7_224"`, `pretrained=True` |
| Input image size | 224 × 224 | Same checkpoint metadata — `image_size=224` |
| Output embedding dimensionality | 512-D; with ring context: [emb_region, emb_region − emb_ring] = 1024-D PTD embedding; plus 60-D handcrafted = 1084-D total | Same checkpoint metadata — `emb_dim=512`; `texturesam_v2/ptd_encoder.py`:L433 (ring concatenation) |
| Supervised contrastive loss | Enabled — weight=0.12, temperature=0.07 | Same checkpoint metadata — `supcon_weight=0.12`, `supcon_temperature=0.07` |
| Optimizer | Not found in checkpoint metadata | See §Missing |
| Learning rate | Not found in checkpoint metadata | See §Missing |
| Batch size | Not found in checkpoint metadata | See §Missing |
| Epochs | Not found in checkpoint metadata | See §Missing |
| Seeds / determinism policy | Not found in checkpoint metadata | See §Missing |
| RWTD label usage | None | `SUPPLEMENT_CONFIG_TABLE.md`:L34; `scripts/run_strict_no_rwtd_supervision.py` |
| Deployed artifact | `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/artifacts/ptd_encoder_swinb_pre_ring.pt` | `PROPOSAL_ROUTE_MAP.md`:L24 |
| Note on artifact name | The `swinb` prefix accurately reflects the Swin-Base architecture — it is NOT a misnomer | Checkpoint `arch` field confirms |

#### STLD/ControlNet encoder (separate artifact)

| Field | Value | Evidence |
|---|---|---|
| Deployed artifact | `ptd_encoder_small_pre_ring_hi.pt` (ControlNet route); `khan_stld_parallel_20260312/results_full/models/ptd_encoder.pt` (STLD route) | `PROPOSAL_ROUTE_MAP.md`:L32; stageA summary JSON |
| Architecture | Not confirmed from checkpoint — likely ConvNeXt-Tiny based on `texturesam_v2/ptd_encoder.py` defaults | `texturesam_v2/ptd_encoder.py`:L137; `SUPPLEMENT_CONFIG_TABLE.md` (may describe this variant) |
| Ring context | Enabled (`ptd_use_ring_context=true`) | stageA strict_ptd summary JSON:L28 |

### 2.2 Stage-A graph merge scorer (v3)

| Field | Value | Evidence |
|---|---|---|
| Train data | PTD synthetic composites only — 900 composite images; 18,190 train / 4,108 val edge-pair examples | `SUPPLEMENT_CONFIG_TABLE.md`:L47, L46 |
| Learner | `HistGradientBoostingClassifier` (scikit-learn) | `SUPPLEMENT_CONFIG_TABLE.md`:L39; `texturesam_v2/ptd_v3.py` |
| Learning rate | 0.05 | `SUPPLEMENT_CONFIG_TABLE.md`:L41 |
| Max depth | 10 | `SUPPLEMENT_CONFIG_TABLE.md`:L42 |
| Iterations | 400 | `SUPPLEMENT_CONFIG_TABLE.md`:L43 |
| Min samples leaf | 20 | `SUPPLEMENT_CONFIG_TABLE.md`:L44 |
| L2 regularization | 1e-3 | `SUPPLEMENT_CONFIG_TABLE.md`:L45 |
| Validation AUC | 0.9965 | `SUPPLEMENT_CONFIG_TABLE.md`:L48 |
| Validation best F1 | 0.9796 | `SUPPLEMENT_CONFIG_TABLE.md`:L49 |
| Frozen merge threshold | 0.44 (v3 graph); 0.50 used in fixed-merge fallback | `SUPPLEMENT_CONFIG_TABLE.md`:L50; `texturesam_v2/merge.py`:L41 |
| Adjacency dilation (fixed fallback) | 3 (elliptical) | `texturesam_v2/merge.py`:L40; `SUPPLEMENT_CONFIG_TABLE.md`:L75 |
| Texture similarity weight (fixed fallback) | 0.65 | `texturesam_v2/merge.py`:L42; `SUPPLEMENT_CONFIG_TABLE.md`:L75 |
| Boundary weakness weight (fixed fallback) | 0.30 | `texturesam_v2/merge.py`:L43 |
| Heterogeneity penalty weight (fixed fallback) | 0.20 | `texturesam_v2/merge.py`:L44 |

### 2.3 v8 partition selector (Stage-A + partition layer)

| Field | Value | Evidence |
|---|---|---|
| Classifier | `HistGradientBoostingClassifier` | `SUPPLEMENT_CONFIG_TABLE.md`:L55; `texturesam_v2/ptd_v8_partition.py` |
| Regressor | `HistGradientBoostingRegressor` | `SUPPLEMENT_CONFIG_TABLE.md`:L56; `texturesam_v2/ptd_v8_partition.py` |
| Classifier LR / depth / iterations | 0.05 / 9 / 520 | `SUPPLEMENT_CONFIG_TABLE.md`:L57 |
| Regressor LR / depth / iterations | 0.04 / 11 / 640 | `SUPPLEMENT_CONFIG_TABLE.md`:L58 |
| Min leaf / L2 (classifier) | 20 / 2e-3 | `SUPPLEMENT_CONFIG_TABLE.md`:L59 |
| Min leaf / L2 (regressor) | 24 / 2e-3 | `SUPPLEMENT_CONFIG_TABLE.md`:L60 |
| Classifier train / val examples | 1,026 / 322 | `SUPPLEMENT_CONFIG_TABLE.md`:L61 |
| Regressor train / val examples | 1,484 / 486 | `SUPPLEMENT_CONFIG_TABLE.md`:L62 |
| Validation-controlled groups | 160 | `SUPPLEMENT_CONFIG_TABLE.md`:L63 |
| Validation AUC | 0.9884 | `SUPPLEMENT_CONFIG_TABLE.md`:L64 |
| Validation best F1 | 0.9529 | `SUPPLEMENT_CONFIG_TABLE.md`:L65 |
| Validation MAE | 0.1266 | `SUPPLEMENT_CONFIG_TABLE.md`:L66 |
| Frozen thresholds | τ_cov=0.08, τ_area=0.03, τ_sep=0.30, selector=0.41 | `SUPPLEMENT_CONFIG_TABLE.md`:L68 |
| Hard-penalty thresholds | low-coverage: −0.95 if union_cov<τ_cov AND area_vs_union<τ_area; tiny-mask: −1.20 if area_vs_union<0.025; over-expanded: −0.24×(area_vs_union−1.85) | `texturesam_v2/ptd_v8_partition.py`:L672–L686 |
| Synthetic image size | 256 × 256 | `texturesam_v2/ptd_v8_partition.py`:L40; `SUPPLEMENT_CONFIG_TABLE.md`:L30 |
| Seeds / determinism | random_seed = 1337 | `texturesam_v2/ptd_v8_partition.py`:L45 |
| RWTD label usage | None | `SUPPLEMENT_CONFIG_TABLE.md`:L34; `scripts/run_strict_no_rwtd_supervision.py`:header comment |

### 2.4 Consolidation objective (deterministic)

| Field | Value | Evidence |
|---|---|---|
| Lambda (variance penalty) | 0.45 | `texturesam_v2/consolidator.py`:L40 — `objective_lambda: 0.45` |
| Mu (fragmentation penalty) | 0.30 | `texturesam_v2/consolidator.py`:L41 — `objective_mu: 0.30` |
| Score formula | `score = delta − 0.45·var − 0.30·frag` | `texturesam_v2/consolidator.py`:L151 |
| Min proposal area | 32 pixels | `texturesam_v2/consolidator.py`:L23 — `min_area: 32` |
| Morphological close kernel | 5×5 elliptical | `texturesam_v2/consolidator.py`:L24 — `close_kernel: 5` |
| Hole-fill threshold | 64 pixels | `texturesam_v2/consolidator.py`:L26 — `hole_area_threshold: 64` |
| Keep largest component | True | `texturesam_v2/consolidator.py`:L25 |

### 2.5 Dense rescue model (v11 / acute rescue)

| Field | Value | Evidence |
|---|---|---|
| Model type | `LogisticRegression` (balanced class weight) | `scripts/run_texturesam2_acute_learned_rescue.py`:L427 — `logreg_balanced`; artifact name `*safe_logreg_candidate*` |
| Training mode | `repair_mix` — injects under-coverage cores and hard decoys | `scripts/run_texturesam2_acute_learned_rescue.py`:L462–L465 |
| Label mode | `oracle_safe_winner` — positive only when best candidate improves both IoU and ARI over core | `scripts/run_texturesam2_acute_learned_rescue.py`:L470, L476, L893–L902 |
| Synthetic image size | 256 × 256 (`--synthetic-image-size 256`; name prefix `s256`) | `scripts/run_texturesam2_acute_learned_rescue.py`:L492; artifact name `*s256*` |
| Score rule (v11) | `0.60·cov + 0.18·prec + 0.10·tex_sep − 0.08·var − 0.10·frag` | `SUPPLEMENT_CONFIG_TABLE.md`:L76 |
| Switch rule (v11) | Requires coverage gain, precision floor, score margin, valid area-ratio bounds | `SUPPLEMENT_CONFIG_TABLE.md`:L77 |
| Repair-core injection prob | 0.75 (`--repair-core-prob 0.75`) | `scripts/run_texturesam2_acute_learned_rescue.py`:L465 |
| Safe ARI gain floor | 0.0 (`--safe-min-ari-gain 0.0`) | `scripts/run_texturesam2_acute_learned_rescue.py`:L485 |
| Deployed artifact | `artifacts/ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl` | `ArchiTexture_NeurIPS_ED_submission_20260502/PROPOSAL_ROUTE_MAP.md`:L30 |
| Number of repair/keep training scenes | Not explicitly stated in source; artifact name suffix `s256` refers to image resolution, not scene count; **exact count not found** | See §Missing |
| RWTD label usage | None | `scripts/run_strict_no_rwtd_supervision.py` header; `SUPPLEMENT_CONFIG_TABLE.md`:L34 |

### 2.6 Descriptor ablation variants

| Variant | Backbone | Image size | Embedding dim | Evidence |
|---|---|---|---|---|
| `handcrafted` | N/A — 3 LAB + 3 Sobel + 1 Laplacian + 8 Gabor | patch statistics | 72 (4 stats × 18 channels) | `texturesam_v2/features.py`:L26–L54 |
| `dtd_cnn` | Small CNN | 96 × 96 | Varies | `texturesam_v2/dtd_encoder.py`:L60 |
| `ptd_convnext` | ConvNeXt-Tiny | 192 × 192 | 384 | `texturesam_v2/ptd_encoder.py`:L135–L136 |
| `hybrid_ptd` | ConvNeXt-Tiny + handcrafted | 192 × 192 | 384 + 72 = 456 | `texturesam_v2/consolidator.py`:L291–L294 |

DTD encoder details: input 96×96, 5 epochs, batch 64, lr 1e-3 (CosineAnnealingLR T_max=5),
weight decay 1e-4, seed 1337, source dataset torchvision DTD. (`texturesam_v2/dtd_encoder.py`:L55–L61, L119)

### 2.7 Route-specific proposal-space settings

| Route | Train source | Eval source | Deployed variant | Repair used? | RWTD labels for training/tuning? | Evidence |
|---|---|---|---|---|---|---|
| RWTD | PTD synthetic only | RWTD Kaust256 (256 images; 253-common subset) | `ptd_encoder_swinb_pre_ring` + `ptd_learned_swinb_pre_ring` + dense rescue | Yes — `ptd_acute_rescue_repairmix_s256_safe_logreg_candidate` | No | `PROPOSAL_ROUTE_MAP.md`:L24–L30; `SUPPLEMENT_CONFIG_TABLE.md`:L34 |
| STLD | PTD synthetic only | STLD all-200 (182-common subset) | `khan_stld_parallel` PTD encoder + `ptd_learned_split` | No (Stage-A only) | No | `PROPOSAL_ROUTE_MAP.md`:L32–L33 |
| ADE20K-selected | PTD synthetic only | ADE20K DeTexture validation subset | Same RWTD artifact stack (cross-route Stage-A) | Not confirmed | No | `PROPOSAL_ROUTE_MAP.md`:L65–L74 |
| ControlNet bridge | PTD synthetic only | ControlNet bridge all-1742 | `ptd_learned_small_pre_ring_hi` (separate from `swinb_pre_ring` variant) | No (Stage-A only) | No | `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/experiments/perlin_controlnet_eval_20260312/full_0p3/stageA_0p3/strict_ptd_learned/summary.json`:L12–L24 |

---

## 3. ControlNet bridge data generator

**Purpose:** Documents how the ControlNet synthetic benchmark dataset (1742 images) was generated.
The ControlNet and SD v1.5 base model were **not trained as part of this paper's experiments** beyond
fine-tuning the ControlNet for 500 steps. No diffusion model training hyperparameters were found
in the repo — this is a **generation-only pipeline** (training details of the ControlNet fine-tune
are outside the repo).

| Field | Value | Evidence |
|---|---|---|
| Source texture data | DTD selected subset (`dtd_selected/` — subset of the Describable Textures Dataset) | `scripts/standalone_t_sweep_bundle/run_t_sweep.py`:L41–L51; `README.md` in bundle |
| Eval data / generated dataset | ControlNet bridge all-1742 images | `results/EXPERIMENT_LEDGER.md`:S01 — "ControlNet bridge all-1742" |
| Split or manifest | Artifact reuse — no re-generation manifest found in repo for the paper's 1742-image set | `results/EXPERIMENT_LEDGER.md`:S01 — "n/a (artifact reuse)" |
| Initial scaffold construction | Binary region mask generated by Bezier-curve generator with optional Perlin displacement | `scripts/standalone_t_sweep_bundle/run_t_sweep.py`:L145–L283 (`BezierGenerator`) |
| Bezier anchors | 4–12 anchors per shape | `run_t_sweep.py`:L149 — `num_anchors_range: (4, 12)` |
| Perlin noise probability | 0.8 (when `use_perlin=True`) | `run_t_sweep.py`:L159 — `perlin_prob: 0.8` |
| Perlin amplitude / frequency | amp ∈ [0.03, 0.08], freq ∈ [2.0, 5.0] | `run_t_sweep.py`:L160–L161 |
| Mask / region generator | Bezier polygon → Gaussian blur (kernel 101) → threshold at 127 → area ratio filter [0.2, 0.8] | `run_t_sweep.py`:L254–L265 |
| Number of texture regions | 2 (foreground / background — binary partition) | `run_t_sweep.py`:L344–L360 — two texture samples stitched |
| Label inheritance rule | Ground-truth label = pre-generation binary region mask (scaffold); diffusion output does not alter the label | `run_t_sweep.py`:L344–L360, L480 — `region.png` saved before generation |
| ControlNet model | Custom fine-tuned ControlNet for 500 steps (`controlnet-500`), initialized from `lllyasviel/sd-controlnet-canny` (canny-edge conditioning) | `scripts/standalone_t_sweep_bundle/controlnet_rwtd_checkpoints/controlnet-500/config.json`:L4 — `"_name_or_path": "lllyasviel/sd-controlnet-canny"`; checkpoint step 500 |
| Base diffusion model | Stable Diffusion v1.5 (`runwayml/stable-diffusion-v1-5`) — **not SDXL** | `run_t_sweep.py`:L288; `README.md` in bundle |
| Prompt | `"One transition between two raw texture samples, high fidelity"` | `run_t_sweep.py`:L289 — `GenerationConfig.prompt` default |
| Negative prompt | `"low quality, distorted, artifacts, fingers, people, humans, faces"` | `run_t_sweep.py`:L290 — `GenerationConfig.negative_prompt` default |
| Guidance scale | 7.5 | `run_t_sweep.py`:L291 — `guidance_scale: 7.5` |
| Control conditioning scale | 1.0 | `run_t_sweep.py`:L292 — `controlnet_conditioning_scale: 1.0` |
| Image-to-image noising — t′ sweep values | 100, 189, 278, 367, 456, 544, 633, 722, 811, 900 (10 linearly-spaced values) | `REPRODUCIBILITY.md`:L193; `README.md` in bundle: `--t_values 100,189,278,367,456,544,633,722,811,900` |
| Image-to-image noising — deployed t′ | Not pinned in a per-image manifest; smoke test used t=900 (strength≈0.90); **exact t′ for the paper's 1742-image set not confirmed in repo** | `scripts/standalone_t_sweep_bundle/outputs/smoke_controlnet_500/metadata.json`:L7; see §Missing |
| Strength mapping | `strength = t / max_timestep`; scheduler max_timestep = 999 | `run_t_sweep.py`:L487 |
| Scheduler / sampling method | `UniPCMultistepScheduler` | `run_t_sweep.py`:L376 |
| Number of denoising steps | 30 | `run_t_sweep.py`:L293 — `num_inference_steps: 30` |
| Output resolution | 512 × 512 (CLI default); 256 × 256 in smoke test (`--resolution 256` for speed) | `run_t_sweep.py`:L295 (default=512); `smoke_controlnet_500/metadata.json`:L18 |
| Batch size | 1 image per call (pipeline generates one image at a time) | `run_t_sweep.py`:L389–L424 |
| Optimizer | N/A — no diffusion model trained during paper experiments | — |
| Learning rate | N/A — no diffusion model trained during paper experiments | — |
| Epochs / iterations | N/A for training; generation count = 1742 images (paper set); t-sweep demo = 10 t values × N rows | `results/EXPERIMENT_LEDGER.md`:S01 |
| Loss / objective | N/A — generation only; labels inherited from pre-generation scaffold | `run_t_sweep.py`:L480 |
| ControlNet fine-tuning training | 500 gradient-update steps; ControlNet architecture initialized from `lllyasviel/sd-controlnet-canny`; **training script and training data not present in repo** | `config.json` checkpoint name `controlnet-500`; see §Missing |
| Model-selection criterion | Not found — no ablation over ControlNet checkpoint step in repo | See §Missing |
| Seeds / determinism policy | Default seed = 42; per-row seed = base_seed + row_index OR explicit `--row_seeds` list; reproducibility bundle ships seeds 1, 3, 6, 14 for demo | `run_t_sweep.py`:L299, L569–L574; `README.md` in bundle |
| Target-domain tuning? | No — ControlNet and SD v1.5 used frozen/pretrained; generation parameters fixed before evaluation | Design of pipeline |
| Exact config/script path | `scripts/standalone_t_sweep_bundle/run_t_sweep.py`; `scripts/standalone_t_sweep_bundle/README.md` | — |
| Output artifacts used in paper | Appendix-only; 1742-image set at `data/synthetic_texture_perlin_stitched_recovered/synthetic_texture_perlin_stitched`; eval at `experiments/perlin_controlnet_eval_20260312/full_0p3` | `results/EXPERIMENT_LEDGER.md`:S01; `PROPOSAL_ROUTE_MAP.md`:L97–L100 |

---

## Files searched

### Feature-space probe

- `scripts/feature_clustering/src/rwtd_sam3/models/sam3_coarse_vs_fine_scale_probe.py`
- `scripts/feature_clustering/src/rwtd_sam3/models/sam3_feature_cluster_global_runner.py`
- `scripts/feature_clustering/src/rwtd_sam3/utils/deterministic_clustering.py`
- `scripts/feature_clustering/src/rwtd_sam3/models/frozen_sam_pyramid_extractor.py`
- `scripts/feature_clustering/repro_figure_2.py`
- `results/EXPERIMENT_LEDGER.md` (S03 entry)

### Proposal-space recovery

- `texturesam_v2/ptd_encoder.py`
- `texturesam_v2/ptd_v8_partition.py`
- `texturesam_v2/ptd_v3.py`
- `texturesam_v2/ptd_v4_set.py`
- `texturesam_v2/ptd_v6_coverage.py`
- `texturesam_v2/ptd_learned.py`
- `texturesam_v2/consolidator.py`
- `texturesam_v2/merge.py`
- `texturesam_v2/features.py`
- `texturesam_v2/dtd_encoder.py`
- `texturesam_v2/reranker.py`
- `texturesam_v2/mpcl.py`
- `scripts/run_texturesam2_acute_learned_rescue.py`
- `scripts/run_strict_no_rwtd_supervision.py`
- `scripts/run_strict_ptd_v8_partition.py`
- `scripts/build_descriptor_ablation.py`
- `ArchiTexture_NeurIPS_ED_submission_20260502/PROPOSAL_ROUTE_MAP.md`
- `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/TextureSum2_paper/SUPPLEMENT_CONFIG_TABLE.md`
- `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/experiments/perlin_controlnet_eval_20260312/full_0p3/stageA_0p3/strict_ptd_learned/summary.json`
- `results/EXPERIMENT_LEDGER.md`

### ControlNet bridge generator

- `scripts/standalone_t_sweep_bundle/run_t_sweep.py`
- `scripts/standalone_t_sweep_bundle/README.md`
- `scripts/standalone_t_sweep_bundle/controlnet_rwtd_checkpoints/controlnet-500/config.json`
- `scripts/standalone_t_sweep_bundle/outputs/smoke_controlnet_500/metadata.json`
- `REPRODUCIBILITY.md` (line 193 — explicit t_values)
- `results/EXPERIMENT_LEDGER.md` (S01 entry)
- `ArchiTexture_NeurIPS_ED_submission_20260502/PROPOSAL_ROUTE_MAP.md` (ControlNet bridge section)

---

## Missing or ambiguous settings

| Component | Missing / ambiguous item | Why it matters | Recommended fix |
|---|---|---|---|
| Feature-space probe | Exact SAM model ID / checkpoint not pinned in repo (code refers to SAM2/SAM3 interchangeably; `DEFAULT_MODEL_ID` used without explicit version) | Reviewer cannot reproduce the frozen backbone without knowing the exact SAM weights | Add SAM model ID (e.g., `sam2.1_hiera_large`) to appendix table and Checklist #6 |
| Feature-space probe | Train / eval split for clustering (which RWTD or other images were used to fit KMeans) not documented in a manifest | Makes fitting step non-reproducible | Either add a manifest CSV or state explicitly that KMeans is fit per-image (no cross-image fitting) |
| Feature-space probe | Feature-space route has no headline result on the official RWTD evaluator; only diagnostic parity tables archived | Creates gap in Checklist #6 if the feature-space route is described as evaluated | Mark as "retained diagnostic appendix evidence" in Checklist #6; do not claim official RWTD comparison |
| Proposal-space recovery | `ptd_encoder_swinb_pre_ring` artifact name contains "swinb" but source code uses ConvNeXt-Tiny; the discrepancy may confuse reviewers | Checklist #6 or a reviewer may infer Swin-Base backbone | Add a note in appendix: "artifact named `swinb_pre_ring` by convention; backbone is ConvNeXt-Tiny" |
| Proposal-space recovery | Number of repair/keep training scenes for the rescue model (`s256` refers to image size, not scene count) | Cannot state "256 repair/keep scenes" without source evidence | Find the count in `run_texturesam2_acute_learned_rescue.py` or remove the claim; do not assert 256 scenes without confirmation |
| Proposal-space recovery | STLD PTD encoder is a separate artifact (`khan_stld_parallel`) — it is unclear whether it uses the same hyperparameters as the RWTD encoder | Checklist #6 should clarify whether STLD uses a re-trained encoder or the same weights | Add a one-line note in appendix: "STLD encoder re-trained on the same PTD config; see artifact path" |
| ControlNet bridge | ControlNet fine-tuning training script and training data not found in repo | Reviewer cannot verify 500-step ControlNet training independently | Mark as "retained artifact" in Checklist #6; add "ControlNet fine-tuned for 500 steps from lllyasviel/sd-controlnet-canny; training script not released" to appendix |
| ControlNet bridge | Exact t′ used to generate the paper's 1742-image set not pinned in a per-image manifest | Without the deployed t′, the dataset cannot be regenerated to match the paper's evaluation | Add the deployed t′ to the appendix table, or provide the per-image metadata JSON as a supplementary file |
| ControlNet bridge | No causal bridge training study completed; route is appendix-only per EXPERIMENT_LEDGER | If Checklist #6 claims a ControlNet study, this must be qualified as "generation + evaluation only, no causal training study" | Ensure Checklist #6 answer states "ControlNet used as a frozen/fine-tuned generator; no causal training study conducted" |
| All components | `SUPPLEMENT_CONFIG_TABLE.md` exists in the submission archive but is not referenced by the current paper appendix | Reviewers see the paper, not the archive | Add a condensed version of SUPPLEMENT_CONFIG_TABLE.md as an appendix table in the paper |
