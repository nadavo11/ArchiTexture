# ArchiTexture — Plain-Language Algorithm Description

**Branch:** `rebuttal/algorithm-variant-audit` · **Date:** 2026-07-24
**Purpose:** one authoritative, reviewer-facing explanation of what the method actually does.
**Provenance rule:** every claim carries a confidence tag — *verified* (checked against a metrics
JSON / model metadata / source line), *strongly supported* (route map + matching numbers, but the
exact artifact is absent), *uncertain*, or *unrecoverable*. Read-only evidence branch:
`rebuttal/canonical-method-rerun` @ `a02fec83`.

> **⚠ Reconciliation note (`FINAL_RECONCILIATION.md`):** where this doc names **RandomForest** for the
> pair/core models, read that as the `ptd_learned` *generation* description — **not** the verified
> deployed class. The retained RWTD path references a HistGB `v9stack` and its bundles are absent, so
> the deployed pair/core class is **unverifiable**. Use architecture-neutral wording in the paper; the
> encoder is **release-recorded** (not runtime-verified) Swin-B. See `WRITER_SAFE_FACTS.md` /
> `WRITER_BLOCKED_FACTS.md`.

---

## 0. The one-sentence version

The paper studies **recoverability**: how much texture-partition quality you can extract from a
**frozen** SAM-style segmenter *without* retraining its backbone or its proposal generator. It does
this at two loci, which are **two separate experiments**, not one system:

1. a **feature-space diagnostic** (cluster frozen features → does texture structure exist at all?), and
2. a **proposal-space readout** (assemble frozen automatic masks into one coherent binary partition).

The proposal-space readout is the paper's operational contribution; the feature probe is auxiliary
diagnostic evidence. (verified — `paper/abstract.tex`; `paper/sections/01_intro.tex`;
`paper/tables/route_protocol.tex`)

---

## 1. What stays frozen, what is learned, what supervision is used

| Component | Frozen or learned | Supervision | Evidence |
|---|---|---|---|
| SAM backbone features | **frozen** | none | `paper/sections/03_problem_formulation.tex:6` (verified) |
| SAM proposal generator / prompt bank | **frozen** | none | `paper/sections/05_proposal_space_recovery.tex:4` (verified) |
| Texture encoder (region embeddings) | **pre-trained, then frozen** | PTD 56-class texture classification | encoder metadata `arch/train_size` (verified, §2) |
| Handcrafted descriptor | **fixed** (no learning) | none | `texturesam_v2/features.py` (verified) |
| Pair-compatibility model | **learned** | PTD synthetic (same-region labels) | `texturesam_v2/ptd_learned.py:903` (verified) |
| Component (core) scorer | **learned** | PTD synthetic (candidate-IoU regression) | `texturesam_v2/ptd_learned.py:934` (verified) |
| Rescue safe-switch classifier + gain regressor (RWTD only) | **learned** | PTD synthetic `repair_mix` / `oracle_safe_winner` | `scripts/run_texturesam2_acute_learned_rescue.py` (verified) |

**No benchmark labels (RWTD/STLD/ControlNet/CAID) are used for training or hyperparameter search.**
All learning is on **PTD synthetic composites only**, seed 1337.
(verified — deployment `summary.json → protocol.uses_rwtd_labels_for_training=false`;
`paper/sections/05_proposal_space_recovery.tex:38`)

---

## 2. The frozen texture encoder — two generations exist

There are **two** trained PTD texture encoders in the repository. They are different generations,
and the paper's deployed RWTD result uses one of them, hash-verified.

| Encoder | arch | dim | img | train / val | role | confidence |
|---|---|---|---|---|---|---|
| **Swin-B** `ptd_encoder_swinb_pre_ring.pt` | `swin_base_patch4_window7_224` | 512 | 224 | **30 000 / 6 000** | **deployed RWTD encoder** | *verified* (sha256 `b0247179…de3c` matches `release_manifest.json`) |
| ConvNeXt-tiny `ptd_convnext_tiny.pt` | `convnext_tiny` | 384 | 192 | **80 000 / 20 000** | entry-point default; descriptor-ablation "PTD-only" | *verified* (checkpoint metadata) |

> The deployed RWTD entry point *defaults* to ConvNeXt, but the **retained RWTD release used Swin-B**
> (the release manifest records the Swin-B sha256). This is a default-vs-deployment discrepancy the
> writing agent should know about. The paper narrative never names either encoder, so no encoder
> claim in the paper is currently wrong. (verified)

---

## 3. Experiment A — the frozen-feature diagnostic (in plain language)

**Question:** if you keep SAM frozen and do the crudest possible thing — cluster its features into
two groups — do you already recover a plausible texture partition? If yes, the backbone is *not*
texture-blind. (verified — `paper/sections/04_feature_space_recovery.tex`)

**What happens to one image:**
1. Feed the image to a **frozen** representation and read one feature tensor.
2. Take the **coarsest** feature level (SAM's `fpn_2`, ≈72×72), and average-pool it (3×3, stride 3)
   onto a ≈24×24 grid. (verified — `proof_outputs/*/prediction_metrics.json`:
   `coarsest_level_name=fpn_2`, `coarsest_pool_kernel_size=3`, `pooled_grid_resolution=24x24`)
3. **L2-normalize each grid location's feature vector** across channels
   (`F.normalize(dim=1)`). (verified — `control_feature_probe.py:107,124`)
4. Optionally **flip-average**: run the image and its mirror, average the aligned feature maps
   (the "flip-avg" variant), which removes left/right positional bias. (verified — variant name
   `feature_cluster_..._flip_avg_coarse_only`; `paper/tables/feature_parity.tex`)
5. **Cluster** the grid vectors into **K = 2** groups with a deterministic cosine k-means
   (farthest-point init, ≤25 iterations). No decoder, no SAM mask refinement. (verified —
   `control_feature_probe.py:134`; `deterministic_clustering.py:48`; `multiscale_refinement_applied=False`)
6. Upsample the 2-cluster label grid back to image size → a binary partition.
7. **Score** it with a partition-invariant mIoU/ARI evaluator (STLD uses direct-foreground because
   its shaped side is canonical). **Ground truth is used only to score, never to fit the clusters**
   (`label_access=evaluation_only`). (verified — `prediction_metrics.json:evaluation_view`,
   `control_feature_probe.py:194`)

**Why it is diagnostic, not a deployable model:** nothing is trained, the backbone is untouched, and
the readout is a fixed 2-way clustering. It cannot be tuned or deployed as a segmenter; it only tests
whether *latent* texture structure exists. The paper deliberately keeps it out of the main
comparison because the available RWTD feature split is 227 public images, not the official 256-image
proposal evaluator. (verified — `paper/sections/04_feature_space_recovery.tex:6`)

**The frozen sources actually probed** (exact protocol per source in `ALGORITHM_TECHNICAL_SPEC.md §A`):

| Source | Identifier | Feature used | In current paper? |
|---|---|---|---|
| SAM2.1 (official adapter) | `facebook/sam2.1-hiera-small` | `fpn_2` pyramid level | yes — feature_parity "SAM2" |
| "SAM3" frozen features | repo `rwtd_sam3` package | coarse `backbone_fpn` | yes — feature_parity "SAM3" |
| DINOv2-small | `facebook/dinov2-small` | last hidden tokens → grid | **no — rebuttal control only** |
| CLIP ViT-B/32 | `openai/clip-vit-base-patch32` | last hidden tokens → grid | **no — rebuttal control only** |
| RGB/Lab/Gabor | `compute_texture_feature_map` (15-ch) | classical texture map | **no — rebuttal control only** |
| Random features | 32-ch Gaussian, seeded | — | **no — rebuttal control only** |

> The paper's Table `feature_parity` compares **SAM2 vs SAM3** (coarse-only and flip-avg). The
> DINOv2 / CLIP / RGB-Lab-Gabor / random **controls live in the untracked `control_feature_probe.py`
> and are a rebuttal addition** — their aggregate numbers are not in the current manuscript.
> (verified — `git status` shows `control_feature_probe.py` untracked; not referenced in `paper/`)

---

## 4. Experiment B — the proposal-space readout (in plain language)

**Question:** the frozen SAM bank already emits many masks. Can a small learned "commitment layer"
above that fixed bank assemble the right fragments into one coherent texture partition — without
touching SAM? (verified — `paper/sections/05_proposal_space_recovery.tex:4`)

**What happens to one image, end to end:**

1. **Frozen proposal bank.** Load the pre-computed SAM prompt-bank masks for the image. The bank is
   fixed evidence; the method never regenerates it. (verified — route map; the deployed RWTD bank
   directory is now empty on disk — *unrecoverable*, see §6)
2. **Encode each proposal.** For every mask, build a **1084-D hybrid descriptor**:
   - a **60-D handcrafted** summary — mean/std/lower-quartile/upper-quartile of a fixed 15-channel
     texture map (LAB colour, Sobel x/y/‖∇‖, Laplacian, 8-filter Gabor bank) inside the mask; plus
   - a **1024-D PTD** part — a 512-D masked-region embedding and a 512-D ring-context contrast term
     from the frozen texture encoder.
   (verified — `paper/sections/05:17`; `texturesam_v2/features.py`; 512-D metadata §2)
3. **Score proposal pairs (learned).** A **RandomForestClassifier** over a **10-D pair-feature
   vector** (descriptor cosine similarity, area ratios, pair IoU, near-contact, weak-boundary
   evidence, union heterogeneity, centroid distance, union-area ratio) predicts whether two
   proposals belong to the same texture region. (verified — `ptd_learned.py:903`; paper §05:19)
4. **Build the compatibility graph.** Threshold the pair scores at τ; connected components of the
   resulting graph are the **candidate merged regions**. (verified — paper §05:19)
5. **Rank candidates → conservative core (learned).** A **RandomForestRegressor** over a second
   **10-D component-feature vector** predicts each candidate's IoU against the synthetic ground
   truth; the top-scoring candidate becomes the conservative core `C*`. (verified — `ptd_learned.py:934`)
6. **(RWTD only) Learned dense rescue.** A denser auxiliary bank proposes rescue candidates `R_k`.
   For each `(C*, R_k)`, a **balanced logistic classifier** decides whether switching is a *safe*
   improvement (`oracle_safe_winner` labels) and a **HistGradientBoostingRegressor** predicts the
   gain. Deployed rule (`candidate_cls`): keep `C*` unless some `R_k` is classified positive, in
   which case output the positive candidate with the highest predicted gain. (verified —
   `run_texturesam2_acute_learned_rescue.py`; deployment `summary.json`; paper §05:23)
7. **Output** one binary partition mask. (verified)

**STLD, ControlNet, CAID stop after step 5** — they never invoke the rescue layer. Only RWTD runs the
full stack. (verified — `paper/tables/route_protocol.tex`; `paper/tables/algorithm_box.tex`; each
route's `strict_ptd_learned/summary.json` has no rescue)

**One documented complication (for the writing agent):** the deployed RWTD *acute-rescue* run also
references an internal **`v9stack` core surrogate** built from the HistGradientBoosting bundles
`ptd_v4_set` / `ptd_v6_coverage` / `ptd_v8_partition` (270 / 1800 / 160 synthetic scenes), used to
*score* candidates during the rescue decision. The paper describes the core as the RandomForest
`ptd_learned` Stage-A, and the certifiable "core-only" number (0.4558 / 0.6812, common-253) matches
the Stage-A hybrid descriptor ablation — so the paper's high-level description is defensible — but the
exact bundle that produced the deployed core masks is **not fully certified** (bundles absent).
(strongly supported / partly uncertain — deployment `summary.json:core_surrogate=v9stack`;
`paper/tables/descriptor_ablation.tex`; `rebuttal/canonical-method-rerun` findings)

---

## 5. Feature probe vs proposal readout — the difference in one paragraph

The **feature probe** never looks at SAM's masks. It clusters SAM's *feature grid* into two groups and
asks whether texture structure is latent in the representation. Nothing is learned; it is a
diagnostic. The **proposal readout** never re-runs the backbone as a segmenter; it treats SAM's
*frozen masks* as fragmented evidence and learns a small tabular commitment layer (pair compatibility
→ core selection → optional rescue) that assembles them into one partition. The probe answers "is the
evidence there?"; the readout answers "can we commit to the right partition from that evidence?".
(verified — `paper/sections/03_problem_formulation.tex:24,26`; `route_protocol.tex`)

---

## 6. What is certified vs what is not (headline)

- **Verified:** the RWTD final masks and their official evaluation (full-256 0.4611/0.6966;
  common-253 0.4645/0.7013); the Swin-B encoder identity (hash); STLD/ControlNet Stage-A numbers;
  the model families in source; the feature-probe protocol.
- **Strongly supported but not hash-verified:** the deployed Stage-A descriptor bundle =
  `ptd_learned_swinb_pre_ring.pkl` (480 samples); the deployed rescue bundle =
  `ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl`.
- **Uncertain:** the rescue training sample count (paper says "256"; entry default is 960; "s256"
  may be an image-size tag — see `TRAINING_COUNT_PROVENANCE.md`).
- **Unrecoverable:** the deployed proposal bank (directory now empty); the deployed Stage-A/rescue
  bundle *contents* (only sha256 survive in the manifest; files absent); the exact v9-core-mask
  producing configuration. (verified — file listing; `release_manifest.json`)
