# ArchiTexture — Technical Specification (both experiments)

**Branch:** `rebuttal/algorithm-variant-audit` · Read-only evidence: `rebuttal/canonical-method-rerun@a02fec83`.
Confidence tags: *verified* / *strongly supported* / *uncertain* / *unrecoverable*.
All source paths are relative to repo root; the anonymized mirror
`ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/proposal_space_route/` contains
byte-identical copies of the `texturesam_v2/` modules cited here.

---

## A. Frozen-feature diagnostic

### A.0 Entry points
- `scripts/feature_clustering/control_feature_probe.py` — foundation+classical control runner
  (SAM2.1 / DINOv2 / CLIP / RGB-Lab-Gabor / random). *(untracked; rebuttal addition)*
- `scripts/feature_clustering/main.py`, `src/rwtd_sam3/` — the archived SAM2/SAM3 probe behind the
  paper's `feature_parity` table.
- `scripts/feature_clustering/src/rwtd_sam3/utils/deterministic_clustering.py` — clustering core.

### A.1 Shared protocol (verified from `proof_outputs/*/prediction_metrics.json` + source)
| Step | Setting | Source |
|---|---|---|
| Feature level | coarsest `fpn_2` (SAM pyramid), 72×72 | `prediction_metrics.json:coarsest_level_name`, `feature_level_resolutions=72x72` |
| Spatial pooling | avg-pool kernel 3, stride 3 → 24×24 grid | `coarsest_pool_kernel_size=3`, `pooled_grid_resolution=24x24` |
| Resample | bilinear `F.interpolate` to target grid | `control_feature_probe.py:106,124` |
| Per-location norm | L2 across channels, `F.normalize(dim=1)` | `control_feature_probe.py:107,124` |
| Flip averaging | mirror pass, aligned-average (flip-avg variant) | variant `..._flip_avg_coarse_only`; `feature_parity.tex` |
| Clustering | deterministic k-means, **K=2**, cosine metric (rows L2-normalized), farthest-point init, ≤25 iters, tol 1e-4 | `control_feature_probe.py:134`; `deterministic_clustering.py:48,86` |
| Refinement | **none** (`multiscale_refinement_applied=False`, `sam_refinement_applied=False`) | `prediction_metrics.json` |
| Upsample | 24×24 label grid → image size | probe eval |
| Evaluator | `architexture_binary_v1`; partition-invariant `best_partition_assignment`; STLD uses `direct_foreground` / `best_foreground_cluster_iou` | `prediction_metrics.json:evaluation_contract,evaluation_view,evaluation_selector` |
| GT usage | **evaluation only** — never used to fit clusters | `prediction_metrics.json:label_access`; `control_feature_probe.py:194` |
| Seed | `--seed` (default fixed); numpy + torch generators seeded | `control_feature_probe.py:170` |

### A.2 Per-source extraction (verified — `control_feature_probe.py:64–126`)
| Source | Load | Feature tensor | Grid mapping | Normalization |
|---|---|---|---|---|
| **SAM2.1 official** `facebook/sam2.1-hiera-small` | SAM2 adapter | `extract_sam_pyramid(img)["fpn_2"]` | bilinear→grid | `F.normalize(dim=1)` |
| **DINOv2-small** `facebook/dinov2-small` | HF `AutoModel` | `last_hidden_state`, drop CLS token, reshape N→√N×√N | bilinear→grid | `F.normalize(dim=1)` |
| **CLIP ViT-B/32** `openai/clip-vit-base-patch32` | HF `CLIPVisionModel` | `last_hidden_state`, drop CLS, reshape | bilinear→grid | `F.normalize(dim=1)` |
| **RGB/Lab/Gabor** | `texturesam_v2.features.compute_texture_feature_map` | 15-channel classical map | bilinear→grid | (map z-scored in features.py) |
| **Random** | seeded `torch.randn` | 32-ch Gaussian at grid | — | — |

### A.3 Clustering core (verified — `deterministic_clustering.py`)
`deterministic_kmeans(data, num_clusters, metric)`: cosine metric L2-normalizes rows
(`l2_normalize_rows`), farthest-point centroid init (`_initialize_farthest_point_centroids`),
empty-cluster repair, deterministic reindex by centroid lexsort. K is fixed at 2 for the binary
probe; `select_num_clusters_by_silhouette/bic` exist but are not used in the binary protocol.

### A.4 Status of aggregate numbers
- Paper `feature_parity.tex` (SAM2/SAM3 × coarse/flip): from an **archived site bundle**; the source
  CSVs (`coarse_only_model_parity.csv`, `flip_averaged_model_parity.csv`, ledger S03) are **not on
  disk in this checkout** → *strongly supported via the paper table, not independently verifiable here*.
- `proof_outputs/*/prediction_metrics.json` are **single-image demo replays** (`sample_index=0`), not
  aggregates; they carry `source_summary_num_evaluated_samples` = STLD 200, CAID 3104, CSTD 500,
  GLAS 80, RWTD-proof 4 (the aggregate RWTD feature split is **227 public images**, paper §04). *(verified)*
- DINOv2/CLIP/random control aggregates: **not yet computed into the paper** *(uncertain — runner present)*.

---

## B. Frozen-proposal supervised readout

### B.0 Entry points (verified — route map, source)
| Route | Deployment script | Eval script |
|---|---|---|
| RWTD full method | `scripts/run_texturesam2_acute_learned_rescue.py` (+ `run_strict_ptd_v11_dense_rescue.py`) | `eval_rwtd_singlemask_official.py` → `TextureSAM_upstream_20260303/eval_no_agg_masks.py` |
| STLD / ControlNet / CAID / DeTexture Stage-A | `run_stagea_learned_only.py`, `run_strict_no_rwtd_supervision.py` | `eval_stld_direct.py`, `eval_two_mask_partition_maskbank.py`, `eval_binary_partition_maskbank.py` |

### B.1 Descriptor (verified — paper §05:17; `texturesam_v2/features.py`; encoder metadata)
```
d_i = [ h_i (60-D handcrafted) ; e_i (1024-D PTD) ]          # total 1084-D
h_i : mean/std/Q1/Q3 of a 15-channel texture map inside mask m_i
      15 channels = LAB(3) + Sobel_x + Sobel_y + |grad| + Laplacian + Gabor bank(8)   # features.py:15–51
e_i : [ region_embedding(512-D) ; ring_context_contrast(512-D) ]  from frozen PTD encoder
      ring context: dilation 9, min 24 px (ptd_ring_dilation=9, ptd_ring_min_pixels=24)  # stageA config
```

### B.2 Learned models — classes in SOURCE (⚠ not the verified *deployed* class)
> **Reconciliation (`FINAL_RECONCILIATION.md §1`):** the table below lists classes as they appear in
> source. It does **not** establish which class produced the **retained RWTD result** — the deployed
> acute-rescue entry point loads the HistGB `v9stack` (not `ptd_learned`/RandomForest), the retained
> core-mask producer config is absent, and all bundles are absent. **For the paper, use
> architecture-neutral wording; only the logistic rescue switch is a verified deployed class.**
| Stage | Class | Source line | Features | Deployed for |
|---|---|---|---|---|
| Pair compatibility | `RandomForestClassifier` | `ptd_learned.py:903` | 10-D pair vector | RWTD/STLD/ControlNet/CAID Stage-A |
| Component (core) scorer | `RandomForestRegressor` | `ptd_learned.py:934` | 10-D component vector (target = candidate IoU) | Stage-A core `C*` |
| Rescue safe-switch | `LogisticRegression` (`logreg_balanced`) | deployment `summary.json:cls_model` | core-vs-candidate `u(C*,R_k)` | RWTD only |
| Rescue gain | `HistGradientBoostingRegressor` | `run_texturesam2_acute_learned_rescue.py` | `u(C*,R_k)` | RWTD only |
| (internal) v9stack core surrogate | `HistGradientBoosting*` in `ptd_v4_set/v6/v8` | `ptd_v4_set.py:379`, `ptd_v6_coverage.py:531`, `ptd_v8_partition.py:901` | scores rescue candidates | RWTD acute run (`core_surrogate=v9stack`) |

> The **strict v3/v4/v6/v8 line uses HistGradientBoosting**, distinct from the deployed RWTD/STLD
> Stage-A `ptd_learned` which uses **RandomForest**. The paper's RF description = `ptd_learned`.
> (verified)

### B.3 Thresholds / decision constants (verified — deployment `summary.json`, config defaults)
| Constant | Value | Source |
|---|---|---|
| Pair threshold τ | tuned on PTD val (bundle-internal) | `ptd_learned` bundle (absent → value not in checkout) |
| Merge threshold (consolidator) | 0.50 | STLD/ControlNet `strict_ptd_learned/summary.json:config.merge.merge_threshold` |
| Merge weights (texture/boundary/hetero) | 0.65 / 0.30 / 0.20 | same |
| `objective_lambda` / `objective_mu` (Stage-A) | 0.45 / 0.30 (STLD/ControlNet); 0.40 / 0.15 (RWTD v8 runner) | route summaries; `run_strict_ptd_v8_partition.py` |
| `min_area` | 32 (Stage-A), 24 (v8 synth) | route summaries |
| Rescue decision | `decision_mode=candidate_cls`, `gain_positive_margin=0.03`, `decision_margin_min=0.0` | deployment `summary.json:bundle` |
| Rescue label mode | `oracle_safe_winner`; core mode `repair_mix` (`repair_core_prob=0.85`) | deployment `summary.json:bundle` |

### B.4 Candidate construction & supervision (verified — paper §05; `ptd_learned.py`)
- **Positive pair label:** two proposals cover the *same* synthetic texture region with sufficient
  purity. **Negative:** different regions / impure union.
- **Component target:** IoU of the candidate union against the synthetic GT partition (regression).
- **Rescue positive:** `oracle_safe_winner` — a rescue candidate is positive only if it improves both
  IoU *and* ARI over the core (with margins); `repair_mix` injects under-coverage cores + hard
  wrong-side decoys. (verified — paper §05:23; `run_texturesam2_acute_learned_rescue.py:462–476`)
- **Training data:** PTD synthetic composites only (`_compose_synthetic` for pair/component;
  `_compose_synthetic_target_union` for the v8 partition line), seed 1337. (verified)

### B.5 Failure / fallback behavior (verified — deployment `summary.json`, source)
- If no rescue candidate is classified positive → **output the conservative core `C*`** (no switch;
  `abstained_count` tracks keep-core). (verified — `summary.json:switching`)
- Stage-A `keep_largest_component=true` on STLD/ControlNet → single-mask output
  (`mean_mask_count_on_present=1.0`). (verified — route summaries)
- Empty/degenerate proposal set → the consolidator falls back to the raw baseline mask
  (route summaries carry a `baseline_masks_root`). (strongly supported)

### B.6 Evaluators (verified)
- **RWTD:** official no-aggregation invariant mIoU/ARI over matched GT instances
  (`eval_no_agg_masks.py`); reports full-256 (512 instances) and common-253 (506 instances).
- **STLD:** direct-foreground mIoU/ARI (shaped side canonical).
- **ControlNet / CAID:** partition-invariant mIoU/ARI.
- **DeTexture ADE20K:** partition-invariant (feature-probe) and Stage-A two-mask partition — *not in
  the current paper*.

---

## C. What the deployed RWTD result is made of (hash-anchored)
From `release_swinb_full256_audit/release_manifest.json` (verified):
- `release_name=architexture_swinb_full256_acute_release`, `policy="swinb_pre_ring core + learned acute rescue"`, `train_data="PTD only"`.
- `ptd_encoder_checkpoint sha256=b0247179…de3c` → **Swin-B, present & hash-matched** (verified).
- `ptd_descriptor_bundle sha256=a7cbaf62… (131 MB)` → **absent on disk** (strongly supported =
  `ptd_learned_swinb_pre_ring.pkl`).
- `acute_rescue_bundle sha256=24855a18… (912 KB)` → **absent on disk**.
- Official eval JSONs: full-256 `0.46110/0.69658`, common-253 `0.46447/0.70131` (verified).
