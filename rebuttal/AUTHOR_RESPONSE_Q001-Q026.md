# Authors' response to "Information still required" (Q001–Q026)

**Branch:** `rebuttal/algorithm-variant-audit` · **Date:** 2026-07-26
**Scope:** read-only reconciliation of the 26 open provenance questions against the
current checkout. No paper edits, no new training. Each item is resolved to one of:

- **RESOLVED** — exact answer recoverable from code or a rooted artifact (path given).
- **PARTIAL** — the class / structure / value is recoverable, but one requested field
  (usually the *deployed* serialized artifact or a subset rerun) is not retained.
- **BLOCKED** — not recoverable from this snapshot; safe fallback wording given.

**Two cross-cutting facts that govern the whole list:**

1. **"Fixed-253" vs "227".** The feature-probe Table 1 was run on the **227-image RWTD
   public test split** (`control_feature_probe.py` `--split test`, `summary.num_samples`).
   The `official_export_common253` directories on disk are **proposal-route** exports
   (RWTD 256 ∩ TextureSAM = 253), *not* feature-route. So every "fixed-253 feature" ask
   (Q005–Q010) requires the identical probe re-run on the 253 set; the 227 numbers are
   real but are labeled 227.
2. **Deployed learned bundles and the proposal bank are absent.** The retained RWTD masks
   and their official eval are reproducible; the *serialized estimators and prompt bank
   that produced them* are not in this snapshot (`overnight_multibank_promptstyle_fixed`
   is an empty dir; `margin_guard_sweep_swin256/.../masks` is empty; deployment
   `summary.json:ptd_checkpoint` is redacted). The **`canonical_method_rerun_2026_07_24`
   bundles are faithful reconstructions, not the deployed artifacts** (v6/v8 thresholds and
   v8 decision surface diverge — `BUNDLE_RECONSTRUCTION_FINDINGS.md`). Class, feature
   dimension, and thresholds below come from those reconstructions and from source; exact
   deployed hashes do not.

---

## A. Feature route — Section 3 / Algorithm 1 / Table 1 (Q001–Q010)

### Q001 — encoder checkpoint revision — **PARTIAL**
The feature-route encoder is **`facebook/sam2.1-hiera-small`**, loaded through Meta's
`sam2`/`SAM2ImagePredictor` wrapped by `Sam2FrozenPyramidFeatureExtractor`
(`control_feature_probe.py:69-73`, `frozen_sam_pyramid_extractor.py`). The **model ID is
exact**; the **exact HF commit revision is not pinned** — `from_pretrained` is called with
no `revision=`. If the question instead means the *proposal-route region encoder*, that is
Swin-Base `ptd_encoder_swinb_pre_ring.pt`, SHA-256
`b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c` (verified;
`WRITER_SAFE_FACTS.md`). **Fallback:** cite the model ID and, if a revision is required,
pin the current HF snapshot hash going forward and state so.

### Q002 — clustered tensor and raw dimensions — **RESOLVED**
Raw SAM2.1-small pyramid: `fpn_0 [32,256,256]`, `fpn_1 [64,128,128]`,
`fpn_2 [256,64,64]` (= `image_embed`). The **clustered tensor is `fpn_2`**, bilinearly
resampled to `[256, 64, 64]` and channel-wise L2-normalized before clustering
(`control_feature_probe.py:104-108`). Generic controls: ViT tokens → square map → 64×64;
low-level = 15-channel → 64×64; random = `[32,64,64]`.

### Q003 — average pooling vs 64×64 bilinear, and flip averaging — **RESOLVED**
Main control uses **64×64 bilinear resampling** (`F.interpolate(..., mode="bilinear",
align_corners=False)`, `control_feature_probe.py:106`) followed by channel L2-norm.
**No flip averaging** — there is no flip/TTA code in the runner. Average pooling appears
**only** in the separate sensitivity study (pooling 1×/2×/4×/8×), never in the main row.

### Q004 — deterministic clustering implementation — **RESOLVED**
`cluster_embedding_map_kmeans` from
`rwtd_sam3/models/sam3_coarse_vs_fine_scale_probe.py`, invoked at
`control_feature_probe.py:134-136` with `num_clusters=2, metric="cosine",
max_iterations=25, tolerance=1e-4`. Deterministic Lloyd k-means with farthest-point init;
nearest-neighbour upsample; permutation-invariant `(mIoU, ARI)` assignment.

### Q005 — SAM2.1-small **fixed-253** feature predictions/metrics — **BLOCKED (rerun)**
Only the **227-image** control exists
(`outputs/rebuttal/feature_probe_controls_rwtd_test_227_official_sam2/`: `summary.json`
0.8860/0.8037, `per_sample_metrics.csv` = 227 rows, `config.json`). No feature-route 253
export exists. **Action:** re-run `control_feature_probe.py --sources sam2.1-small` on the
253 index to emit per-image CSV + aggregate JSON + manifest + config. **Fallback:** report
the number as the 227-image public-test control, not fixed-253.

### Q006 — SAM2.1-**large** fixed-set — **BLOCKED**
`SOURCES` contains only `sam2.1-hiera-small` (`control_feature_probe.py:45-49`). No large
checkpoint, config, or artifact retained. **Action:** add the large model ID and rerun;
otherwise omit the row.

### Q007 — **DINOv3** fixed-set — **BLOCKED**
No DINOv3 code or artifact anywhere in the tree (grep over `.py/.md/.json`). Only
`facebook/dinov2-small` exists. **Fallback:** report DINOv2 (Q009) and drop DINOv3, or add
a DINOv3 source and rerun.

### Q008 — named segmentation-focused representation — **BLOCKED**
No Mask2Former / OneFormer / SEEM / segmentation-specialist backbone in code or outputs —
only a generic planned Table-1 row. **Action:** name a concrete model + checkpoint and run
it through the identical probe, or remove the row.

### Q009 — DINOv2 and CLIP **fixed-253** — **PARTIAL**
227-image results exist: DINOv2-small **0.7465/0.5500**, CLIP ViT-B/32 **0.7134/0.4945**
(`feature_probe_controls_rwtd_test_227/summary.json`). Same 253 rerun as Q005 is required
for a fixed-set row.

### Q010 — RGB/Lab/Gabor and random **fixed-set** controls — **PARTIAL**
Implemented and rooted at 227 images: RGB/Lab/Gabor **0.6519/0.3993**, random
**0.3292/0.0003**. Exact grid **64×64**; random = `torch.randn((32,64,64))` under a CPU
generator seeded with `--seed` (**default 0**), `control_feature_probe.py:96-98`. Needs the
253 rerun for a fixed-set row; grid and seed are already exact.

---

## B. Proposal route — Sections 4–5 / Tables 2–3 (Q011–Q021)

> Estimator classes, feature dimensions, and thresholds below are extracted from the
> reconstructed `*_swinb_matched.pkl` bundles in
> `results/canonical_method_rerun_2026_07_24/artifacts/` and from source. They are
> **reconstructions**; deployed hashes are absent (see cross-cutting fact 2).

### Q011 — frozen proposal generator, checkpoint, settings, bank hash — **BLOCKED**
Known: frozen **SAM2.1-small** family; merge code `build_promptstyle_multibank.py`
(filters <16px, dedups, optional per-image cap); retained roots named
`overnight_multibank_promptstyle_fixed` (RWTD) and `khan_synthetic_gallery_20260312/
promptstyle` (STLD). **Not recoverable:** the bank directory is empty on disk, and the
extraction command / AMG settings / source-root list / bank checksum are not in the ledger.
**Fallback:** state that proposals are precomputed/released and limit the reproducibility
claim accordingly (already in `WRITER_BLOCKED_FACTS.md §5`).

### Q012 — retained proposal filtering / ordering — **PARTIAL**
Two different minimum areas coexist: the **bank merge** filters `<16 px`
(`build_promptstyle_multibank.py`), while the **readout bundles carry `min_area = 24`**
(all four reconstructed bundles). The exact retained end-to-end invocation is not pinned;
report the readout `min_area=24` and the bank `<16px` as *distinct* stages, do not conflate.

### Q013 — repair-candidate source for the best-combination test — **BLOCKED**
The deployed run reads precomputed dense candidates from
`--v9-masks-root = margin_guard_sweep_swin256/margin_0p0/masks`, which is **empty on disk**;
the audit-cases manifest and producing config are absent (`FINAL_RECONCILIATION.md §1`).

### Q014 — serialized estimator for the learned single selector — **PARTIAL**
Class is **`HistGradientBoostingClassifier`** (v4_set `selector_model`), reconstruction
`n_features_in_=16`, `selector_threshold=0.30` (**exact match** to the deployed value per
`BUNDLE_RECONSTRUCTION_FINDINGS.md` faithfulness table). Deployed serialized bundle/hash is
redacted/absent. **Fallback:** "a learned tabular single selector (gradient-boosted
classifier)"; do not publish a deployed hash.

### Q015 — single-selector feature vector / targets / encoder / param count — **PARTIAL**
v4_set: **16-D** feature vector; `HistGradientBoostingClassifier`, `max_iter=420`,
`n_iter_=420`, `learning_rate=0.05`; positive target = candidate whose IoU with the
synthetic target partition is highest/above threshold; region encoder **ConvNeXt-tiny**
(reconstruction) / **Swin-Base** (deployed release record). Boosted-tree "parameter count"
is not a single scalar; report `n_iter_ × max_leaf_nodes` instead. Deployed bundle absent.

### Q016 — deployed pair-compatibility estimator — **RESOLVED (class) / BLOCKED (hash)**
**`HistGradientBoostingClassifier`** (v3 graph `pair_model`), **not RandomForest** — this
corrects the manuscript. RandomForest is a *different generation* (`ptd_learned`, 480) that
the deployed acute entry point never imports (`FINAL_RECONCILIATION.md §1`). Reconstruction
`n_features_in_=10`. Deployed bundle hash absent.

### Q017 — pair features / threshold / graph rule / tie behavior — **PARTIAL**
**10 pair features** (cosine sim; smaller/larger area fraction; pair IoU; near-contact
ratio; boundary-contact ratio; weak-boundary score; union heterogeneity; centroid distance;
union area fraction — evidence report §2). **Threshold:** reconstruction `pair_threshold =
0.49`; deployed 0.44–0.46 (faithfulness table). **Graph rule:** edges with
`prob ≥ threshold` → connected components; `adjacency_dilation = 3`; merge constants
`strong_prob 0.62 / gain 0.06 / neg 0.28 / absorb 0.02`. **Tie behavior** is not explicitly
documented in retained metadata — flag as an open spec detail.

### Q018 — candidate-ranking features / estimator / targets / rule / param count — **PARTIAL**
`HistGradientBoostingRegressor` at every stage; feature dimension grows by stage:
v3 component **10-D** (`score_model`, `max_iter=520`, `n_iter_=520`, lr 0.04); v6 **20-D**;
v8 partition **26-D** (`regression_model`, `max_iter=640`). Target = IoU with the synthetic
target partition; rule = `argmax` predicted score. Deployed bundle absent.

### Q019 — automatic repair-candidate generator and fallback — **BLOCKED**
The dense-candidate source is the same empty `margin_guard_sweep_swin256/.../masks`; the
retained run args and candidate manifest are absent (same root cause as Q013).

### Q020 — repair switch / gain features, estimator, thresholds, order, params — **PARTIAL**
**Switch = logistic** (`cls_model = "logreg_balanced"`, verified from deployment
`summary.json`); decision rule `candidate_cls` under `oracle_safe_winner` labels
(switch positive only when the best dense candidate improves **both** IoU and ARI over the
core). **Gain = `HistGradientBoostingRegressor`** (training default; deployed bundle
`24855a18…` absent — strongly supported, not verified). Switch/gain feature vectors and
thresholds are not recoverable (bundle absent). **Fallback:** "a logistic safe-switch plus a
learned gain model."

### Q021 — training sets / splits / counts / labels / seeds / hashes — **PARTIAL**
**Seed 1337**, PTD-only, no benchmark labels (deployment `summary.json:protocol`). Counts
by generation, **kept separate** (never merged — `TRAINING_COUNT_PROVENANCE.md`):
480 (`ptd_learned` RWTD Stage-A), 1600 (`ptd_learned_split` STLD Stage-A),
900/270/1800/160 (v3/v4/v6/v8 HistGB), rescue count **unrecorded** (paper "256" unverified;
`s256` = image size). Encoders: Swin-B 30k/6k (hash `b0247179…`, verified), ConvNeXt-tiny
80k/20k. Most deployed bundle hashes are absent; only the encoder hash is verified.

---

## C. Comparators & supplementary datasets — Sections 6–7 / appendix (Q022–Q026)

### Q022 — matched default-SAM prediction set — **PARTIAL**
Raw SAM2.1-small aggregate is rooted (RWTD full-256 **0.1615/0.2183**;
`sam2_original_baselines_20260313/`, `paper_repro/.../rwtd_sam2_original_summary.json`).
**Missing:** the retained 253-mask set, a per-image evaluator JSON on 253, and the source
visualization panel. **Action:** export the 253 default-SAM masks + evaluator JSON + figure
panel from the baseline run.

### Q023 — STLD full spec — **PARTIAL**
Bundle **`ptd_learned_split.pkl`** present
(`experiments/khan_synthetic_gallery_20260312/models/`); summaries present
(`stld_texturesam0p3_maskbank_summary.json`, `final_round_learned_single_selector_stld/`).
Proposal generator = SAM2.1-small promptstyle bank; learners = `ptd_learned` Stage-A
(no RWTD rescue); ~1600 scenes; evaluator = direct-foreground. **Missing:** the exact
STLD-parallel encoder architecture and the retained scene manifest/thresholds.

### Q024 — ADE20K crop manifest / GT / algorithm / evaluator / result — **PARTIAL, not-in-paper**
Manifest present (`detexture_ade20k/detexture_validation_manifest.csv`, 56 crops) with
partition and sam2_original summaries; Stage-A result **0.5008/0.3675** (invariant), feature
result **0.7435/0.5532** (do not substitute one for the other). **Conflict:** the 697
ADE20K *training* crops must not be mixed with the 56 *validation* crops — use 56-val only.
**Governing decision:** DeTexture/ADE20K is **absent from `paper/`** → per
`FINAL_RECONCILIATION.md §2` it is REMOVE (omit), not a paper subsection.

### Q025 — ControlNet archive / manifest / grouping / label rule / result — **PARTIAL**
Result **0.6803/0.6039** all-1742, partition-invariant, Stage-A
(`controlnet_partition_summary.json`; raw SAM `controlnet_sam2_original_summary.json`).
Generation: SD1.5 + bundled `controlnet-500`, 512px, UniPC 30 steps, guidance 7.5,
conditioning 1.0, seed 42. Grouping = `ptd_learned` Stage-A; labels inherited from the two
stitched sides. **Missing:** the deployed `t′` provenance for the 1742 release is rooted
only under `full_0p3`; no strength/label-validity sweep. Keep ControlNet **supporting-only**.

### Q026 — DeTexture quantitative (mIoU/ARI/NMI) — **PARTIAL, not-in-paper**
Feature result **0.7435/0.5532** with `bundle_detexture_fc_eval/summary.json` and
`two_mask_partition_summary.json` on disk; K supplied = 2; same clustering config as the
feature probe. NMI is not emitted by the current evaluator (only mIoU/ARI). Same
paper-membership caveat as Q024 — supplementary/removed, not a headline row.

---

## Summary status table

| Q | Topic | Status |
|---|---|---|
| Q001 | feature encoder revision | PARTIAL (model ID exact; HF revision unpinned) |
| Q002 | tensor dims | **RESOLVED** |
| Q003 | pool vs bilinear / flips | **RESOLVED** |
| Q004 | clustering impl | **RESOLVED** |
| Q005 | SAM2.1-small fixed-253 | BLOCKED (rerun on 253) |
| Q006 | SAM2.1-large | BLOCKED (no artifact) |
| Q007 | DINOv3 | BLOCKED (no code/artifact) |
| Q008 | segmentation-focused rep | BLOCKED (planned row only) |
| Q009 | DINOv2 / CLIP fixed-253 | PARTIAL (227 exists) |
| Q010 | RGB/Lab/Gabor + random fixed-set | PARTIAL (227 exists; grid+seed exact) |
| Q011 | frozen generator / bank hash | BLOCKED (bank empty) |
| Q012 | proposal filtering/ordering | PARTIAL (16px bank vs 24 readout) |
| Q013 | repair-candidate source | BLOCKED (masks dir empty) |
| Q014 | single-selector estimator | PARTIAL (class known; hash absent) |
| Q015 | single-selector spec | PARTIAL (16-D; deployed bundle absent) |
| Q016 | pair-compat estimator | RESOLVED class (HistGB, not RF) / hash BLOCKED |
| Q017 | pair features/threshold/rule | PARTIAL (tie behavior open) |
| Q018 | candidate ranker | PARTIAL (10/20/26-D; hash absent) |
| Q019 | repair generator/fallback | BLOCKED (masks dir empty) |
| Q020 | repair switch/gain | PARTIAL (switch=logistic verified; gain absent) |
| Q021 | training sets/seeds/hashes | PARTIAL (seed 1337; most hashes absent) |
| Q022 | default-SAM prediction set | PARTIAL (aggregate rooted; 253 masks/figure missing) |
| Q023 | STLD spec | PARTIAL (bundle present; encoder/manifest missing) |
| Q024 | ADE20K subsection | PARTIAL / not-in-paper (REMOVE) |
| Q025 | ControlNet result | PARTIAL (rooted; t′ sweep missing) |
| Q026 | DeTexture quantitative | PARTIAL / not-in-paper |

**Resolvable now by rerun (no missing provenance):** Q005, Q009, Q010 (feature probe on the
253 index), Q022 (export 253 default-SAM masks/JSON/figure). **Genuinely unrecoverable from
this snapshot (need the original authors' off-disk artifacts):** Q011, Q013, Q019, and the
deployed hashes behind Q014/Q016/Q020/Q021. **Add-a-model decisions (not provenance):**
Q006, Q007, Q008.
