# SECTION 1 — Rebuttal / V4 evidence manifest

Date: 2026-07-27 · Branch: `rebuttal/algorithm-variant-audit` · GPU: RTX A5000
Status vocabulary: **Verified / Failed / Blocked / Rerun required / Author input required.**
"Verified" is used only when the number **and** its implementation are traceable.

---

## Priority 1 — additional frozen segmentation control — **Verified**

**Model chosen:** Mask2Former (`facebook/mask2former-swin-small-coco-instance`).

- **Why this model:** it is a dedicated *universal-segmentation specialist* (not a generic
  self-supervised or contrastive backbone), so it directly tests whether segmentation-trained
  dense features — as opposed to SAM's promptable features — recover a class-agnostic texture
  partition. It is small-class (Swin-small), matching the other small controls
  (SAM2.1-small, DINOv2-small) for a fair comparison, and integrates cleanly through the
  existing `transformers` path with no new dependency.
- **Scientific control it provides:** separates "SAM-specific" from "segmentation-model-general."
  If a non-SAM segmentation specialist also recovers the partition, the feature-route signal is
  not unique to SAM; if it lags, SAM's promptable features are comparatively stronger. Result:
  it recovers strongly (0.8223/0.7109) but **below** SAM2.1-small — consistent with the paper's
  diagnostic framing (strong frozen reps recover; random collapses) without over-claiming SAM
  uniqueness.
- **Exact feature tensor:** `pixel_decoder_last_hidden_state`, shape `[256, 96, 96]` — the
  per-pixel mask-embedding space the segmentation head decodes masks from (the structural
  analogue of SAM's `fpn_2 [256, 64, 64]`).
- **Resolution matching:** bilinear resize `[256,96,96] → [256,64,64]`, channel-wise L2
  normalization, then the identical deterministic cosine K=2 clustering / nearest upsample /
  permutation-invariant mIoU-then-ARI as every other Table-1 row.
- **Runner:** `scripts/feature_clustering/run_fixed253_feature_controls.py` (`ExtendedSource`).
- **Artifact:** `outputs/rebuttal/feature_probe_controls_rwtd_fixed253_mask2former/`.

**Complete fixed-253 Table 1** (official RWTD-256 population restricted to the 253 common IDs;
feature-probe permutation-invariant evaluator; grid 64×64; deterministic cosine K=2; seed 0):

| Rank | Source | mIoU | ARI |
|---:|---|---:|---:|
| 1 | SAM2.1-small | 0.8901 | 0.8100 |
| 2 | DINOv3-vits16 | 0.8660 | 0.7632 |
| 3 | SAM2.1-large | 0.8353 | 0.7255 |
| 4 | Mask2Former-swin-small | 0.8223 | 0.7109 |
| 5 | DINOv2-small | 0.7487 | 0.5525 |
| 6 | CLIP ViT-B/32 | 0.7068 | 0.4836 |
| 7 | RGB/Lab/Gabor | 0.6547 | 0.4037 |
| 8 | Random | 0.3300 | 0.0003 |

No fair-integration flag was raised: the pixel-decoder tensor is a genuine dense feature map
matched to the same grid; no head outputs or task-specific logits were used.

---

## Priority 2 — statistical support — **Verified** (CIs/effect sizes) / seed variance **Blocked**

Runner: `scripts/v4_paired_stats.py` · Outputs: `outputs/rebuttal/v4_stats/paired_stats.{json,csv}`
(paired, identical IDs, per-image preserved, 10,000 bootstrap resamples, seed 0).

**Family A — feature Table 1 (SAM2.1-small reference, fixed-253, paired):** every source is
significantly below SAM2.1-small at 95% (all diff CIs exclude 0).

| vs SAM2.1-small | Δ mIoU [95% CI] | Cohen's dz | Δ ARI [95% CI] |
|---|---|---:|---|
| DINOv3 | +0.024 [+0.005, +0.043] | 0.16 | +0.047 [+0.015, +0.077] |
| SAM2.1-large | +0.055 [+0.030, +0.081] | 0.25 | +0.085 [+0.044, +0.126] |
| Mask2Former | +0.068 [+0.039, +0.098] | 0.29 | +0.099 [+0.055, +0.144] |
| DINOv2 | +0.141 [+0.117, +0.165] | 0.74 | +0.258 [+0.218, +0.296] |
| CLIP | +0.183 [+0.159, +0.208] | 0.94 | +0.326 [+0.287, +0.365] |
| RGB/Lab/Gabor | +0.236 [+0.210, +0.261] | 1.13 | +0.406 [+0.365, +0.448] |
| Random | +0.560 [+0.542, +0.577] | 3.81 | +0.810 [+0.779, +0.838] |

**Family B — proposal oracle gaps (RWTD full-256, official evaluator, paired):**

| comparison | Δ mIoU [95% CI] | significant |
|---|---|---|
| final − core (repair gain) | +0.018 [+0.002, +0.037] | yes (small) |
| bank_upper − final (oracle gap) | +0.168 [+0.134, +0.202] | yes (large) |
| single_oracle − final | +0.124 [+0.089, +0.159] | yes |

Interpretation: the bank upper bound and even a single GT-selected proposal remain
significantly above the deployed method → remaining error is **commitment**, not evidence
absence.

**Seed variance for learned proposal methods — Blocked (not synthesized).** No seed-specific
deployment runs exist on disk; the deployed acute-rescue run is a single run and its metadata
records no seed sweep. Training seed is 1337 (single). Per the rules, variance is **not**
fabricated; see MIQ (deployed bundles off-disk).

---

## Priority 3 — proposal-method provenance — **Partial (class/schema Verified; deployed bundles Blocked)**

Recovered (from reconstructed bundles + source; see MISSING_INFORMATION_QUESTIONS for the
deployed-hash gaps):

| Method | Learner (class) | Features | Threshold / rule | Deployed bundle |
|---|---|---|---|---|
| simple proposal-selection baseline (medoid) | none (heuristic) | descriptor centrality | medoid singleton | n/a (Verified) |
| learned one-proposal selector | HistGradientBoostingClassifier | 16-D | selector 0.30 | **Blocked (MIQ-07)** |
| grouping without repair (Stage-A core) | HistGB pair(10-D)+score(10-D); graph CC | pair_threshold 0.49 (dep. 0.44–0.46), adjacency_dilation 3 | connected components ≥ threshold | **Blocked (MIQ-01)** |
| grouping with repair (full) | + logistic switch (`logreg_balanced`) + HistGB gain | switch under `oracle_safe_winner` | switch positive ⇒ argmax gain | **Blocked (MIQ-03/04)** |
| best single proposal (GT) | oracle | — | GT-argmax single | Verified (per-image CSV) |
| best allowed combination (GT) | oracle | — | GT-argmax topk union | Verified (per-image CSV) |
| bank upper bound (GT) | oracle | — | GT-argmax over all candidates | Verified (per-image CSV) |

Proposal-bank generation settings, filtering thresholds beyond `min_area=24` (readout) /
`<16px` (bank merge), repair-candidate generation, and deployed serialized bundles are
**Blocked** — see MIQ-01…04. min_area discrepancy (16 bank vs 24 readout) is flagged, not
merged.

---

## Priority 4 — RWTD operational failure audit — **Verified**

Runner: `scripts/v4_operational_audit.py` · Outputs: `outputs/rebuttal/v4_operational_audit/`
(`per_image_categories.csv`, `representative_cases.csv`, `representative_cases_contact_sheet.png`,
`audit_summary.json`). Metric = retained oracle per-image **permutation-invariant partition IoU**
(mean 0.7642), which is distinct from the no-agg headline 0.4611 — declared, not conflated.

Precedence (fixed before counting): SUCCESS → NO_SUITABLE_PROPOSAL → SINGLE_AVAILABLE_NOT_SELECTED
→ FRAGMENTS_MISGROUPED → WRONG_COMPLEMENTARY_SIDE → CORRECT_REGION_UNDERCOVERED →
LOW_MARGIN_AMBIGUITY → RESIDUAL. Thresholds in `audit_summary.json`.

> **Note (writer audit):** this V4-P4 table uses the stricter SUCCESS = mIoU≥0.5 AND coherent-side.
> The **canonical writer numbers** are the campaign Exp 6 table (SUCCESS 79.7% / commitment 17.2% /
> absence 0.8%, full 8-category table summing to 100%) in `FINAL_WRITER_EVIDENCE_PACKET.md` §2. Both
> are reproducible from the same retained oracle CSV; do not mix them.

| Category | Count (n=256) | Proportion |
|---|---:|---:|
| SUCCESS | 195 | 76.2% |
| SINGLE_AVAILABLE_NOT_SELECTED | 50 | 19.5% |
| WRONG_COMPLEMENTARY_SIDE | 6 | 2.3% |
| NO_SUITABLE_PROPOSAL | 2 | 0.8% |
| CORRECT_REGION_UNDERCOVERED | 2 | 0.8% |
| LOW_MARGIN_AMBIGUITY | 1 | 0.4% |
| FRAGMENTS_MISGROUPED | 0 | 0.0% |
| RESIDUAL_UNCLASSIFIED | 0 | 0.0% |

**Headline:** the dominant failure (19.5%) is a *suitable single proposal available but not
selected*; only 0.8% are genuine evidence-absence. Zero residual → taxonomy is exhaustive, not
forced. **Limitations note:** categories that depend on bank availability
(NO_SUITABLE_PROPOSAL, SINGLE_AVAILABLE_NOT_SELECTED, FRAGMENTS_MISGROUPED) use the retained
oracle per-image CSV, not the original (empty) bank, so they are reproducible from retained
outputs but not re-derivable from the bank. FRAGMENTS_MISGROUPED=0 is a precedence artifact
(single-proposal misses are counted first); it is not a claim that fragment-grouping never
fails.

---

## Priority 5 — secondary experiments

### STLD — **Partial (Verified where rooted; encoder + manifest Blocked → MIQ-06)**
- Proposal generator: SAM2.1-small promptstyle bank (`khan_synthetic_gallery_20260312/promptstyle`). Verified.
- Grouping model / supervision: `ptd_learned` Stage-A (no RWTD rescue), PTD/MPEG7 synthetic, seed 1337. Verified.
- Evaluator: direct-foreground; all-200 0.6705/0.7249, common-182 0.7195/0.7791. Verified (on-disk metrics).
- Bundle: `ptd_learned_split.pkl`. Verified present.
- **Blocked:** exact STLD-parallel **encoder architecture** and retained scene manifest/count (MIQ-06).

### ADE20K refined crops — **Recommend removal**
Conflicting legacy populations (697 training crops vs 56 validation crops) cannot be cleanly
reconciled from retained manifests, and DeTexture/ADE20K is **absent from `paper/`**. Per the
brief, recommend **removing the quantitative ADE20K result** rather than preserving an
ambiguous experiment. On-disk 56-val artifacts exist (Stage-A 0.5008/0.3675; feature
0.7435/0.5532) but should stay out of the paper. **Status: Removed (recommended).**

### ControlNet — **Verified (supplementary, retained claim only)**
All-1742 partition-invariant Stage-A 0.6803/0.6039 (`controlnet_partition_summary.json`); raw
SAM `controlnet_sam2_original_summary.json`. Generation: SD1.5 + `controlnet-500`, 512px, UniPC
30 steps, guidance 7.5, seed 42. Kept supplementary; no stronger bridge-validity claim (t′
sweep not rooted).

### DeTexture — **Verified (supplementary), not-in-paper**
Feature 0.7435/0.5532 rooted; kept out of paper (same membership caveat as ADE20K).

---

## Priority 6 — one-command validation — **Verified**

`python scripts/v4_validate.py` → **16/16 checks passed**.
Output: `outputs/rebuttal/v4_validation/reproducibility_report.{md,json}`. Validates artifact
hashes, re-derives Table 1 (fixed-253) and Table 2/3 (proposal) aggregates from retained
per-image outputs, and regenerates the paired-stats + operational-audit files from a clean
process. **Scope limit (stated in report):** the proposal bank and learned bundles are off-disk
and are NOT regenerated end-to-end.

---

## Artifacts + SHA-256 (see reproducibility_report.json for full list)
- `outputs/rebuttal/feature_probe_controls_rwtd_fixed253{,_dinov3,_addamodel,_mask2former}/`
- `outputs/rebuttal/default_sam_fixed253/eval.json`
- `outputs/rebuttal/v4_stats/paired_stats.{json,csv}`
- `outputs/rebuttal/v4_operational_audit/{per_image_categories.csv,representative_cases.csv,contact_sheet.png,audit_summary.json}`
- `outputs/rebuttal/v4_validation/reproducibility_report.{md,json}`
- Scripts: `run_fixed253_feature_controls.py`, `v4_paired_stats.py`, `v4_operational_audit.py`, `v4_validate.py`
