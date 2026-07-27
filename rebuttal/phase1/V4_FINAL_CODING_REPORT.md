# V4 — Final Coding Report

> **CORRECTION (writer audit, post-`5f5c7fdd`):** two statements below were superseded by the
> final campaign's paired-bootstrap results. (1) "all headline diffs significant at 95%" holds only
> for the FEATURE family — the learned repair method is **not** significantly better than the simple
> medoid / agglomerative grouping baselines on **mIoU** (its established edge is **ARI**); see
> `FINAL_WRITER_EVIDENCE_PACKET.md` §3 and `SCIENTIFIC_FLAGS.md` SF-02. (2) The "76.2% success /
> 19.5%" audit numbers are the stricter-success V4-P4 variant; the canonical writer numbers are
> Exp 6 = **79.7% / 17.2% / 0.8%** (§2 of the packet). Numbers in this historical report are left
> in place with this banner.

**Branch:** `rebuttal/algorithm-variant-audit` · **Commit:** `b1e071de` · **Date:** 2026-07-27
**GPU:** NVIDIA RTX A5000 · **No paper narrative changed.**

Status vocabulary: **Verified / Failed / Blocked / Rerun required / Author input required.**
Rule applied throughout: never "Verified" unless the number **and** its implementation are
traceable. Where the deployed artifact is off-disk, the class/schema is reported at
reconstruction level and the deployed identity is marked Blocked with a specific `MIQ-` id.

---

## 1. Experiments run + exact commands

```bash
# P1 — additional frozen segmentation control (Mask2Former) + full fixed-253 Table 1
python scripts/feature_clustering/run_fixed253_feature_controls.py --sources mask2former \
  --output-dir outputs/rebuttal/feature_probe_controls_rwtd_fixed253_mask2former

# (prior turns, same runner — reproduce any time:)
python scripts/feature_clustering/run_fixed253_feature_controls.py \
  --sources sam2.1-small dinov2 clip rgb-lab-gabor random
python scripts/feature_clustering/run_fixed253_feature_controls.py --sources dinov3 \
  --output-dir outputs/rebuttal/feature_probe_controls_rwtd_fixed253_dinov3
python scripts/feature_clustering/run_fixed253_feature_controls.py --sources sam2.1-large \
  --output-dir outputs/rebuttal/feature_probe_controls_rwtd_fixed253_addamodel

# Q022 default-SAM fixed-253 (official no-agg evaluator; full-256 reproduced first to validate GT)

# P2 — paired bootstrap 95% CIs + effect sizes
python scripts/v4_paired_stats.py

# P4 — RWTD operational failure audit + 12-case contact sheet
python scripts/v4_operational_audit.py

# P6 — one-command validation
python scripts/v4_validate.py        # -> 16/16 checks
```

---

## 2. Priority status board

| # | Priority | Status | One-line result |
|---|---|---|---|
| P1 | Additional frozen segmentation control | **Verified** | Mask2Former pixel-decoder features, fixed-253 = 0.8223/0.7109 (below SAM2.1-small) |
| P2 | Statistical support (CIs, effect sizes) | **Verified** | all headline diffs significant at 95%; oracle gap +0.168 mIoU |
| P2b | Learned-method seed variance | **Blocked** | no seed-specific runs on disk; variance NOT synthesized |
| P3 | Proposal-method provenance | **Partial** | classes/feature-schemas/thresholds recovered; deployed bundles Blocked (MIQ-01..07) |
| P4 | RWTD operational failure audit | **Verified** | 76.2% success; dominant failure = single-available-not-selected (19.5%); evidence-absence only 0.8% |
| P5 | STLD | **Partial** | generator/grouping/evaluator Verified; encoder+manifest Blocked (MIQ-06) |
| P5 | ADE20K refined crops | **Removed (recommended)** | conflicting manifests, not-in-paper → withhold quantitative result |
| P5 | ControlNet / DeTexture | **Verified (supplementary)** | retained claims only |
| P6 | One-command validation | **Verified** | `python scripts/v4_validate.py` → 16/16 |

---

## 3. Priority 1 — additional frozen segmentation control — **Verified**

**Model chosen:** Mask2Former (`facebook/mask2former-swin-small-coco-instance`).

- **Why this model:** a dedicated *universal-segmentation specialist* (not a generic SSL /
  contrastive backbone), so it directly tests whether segmentation-trained dense features — as
  opposed to SAM's promptable features — recover a class-agnostic texture partition. Small-class
  (Swin-small) to match SAM2.1-small / DINOv2-small for a fair comparison; integrates through
  the existing `transformers` path with no new dependency.
- **Scientific control it provides:** separates "SAM-specific" from "segmentation-model-general."
  A non-SAM segmentation specialist that also recovers the partition shows the feature-route
  signal is not unique to SAM; if it lags, SAM's features are comparatively stronger. Result: it
  recovers strongly (0.8223/0.7109) but **below** SAM2.1-small — consistent with the paper's
  diagnostic framing without over-claiming SAM uniqueness.
- **Exact feature tensor:** `pixel_decoder_last_hidden_state`, shape `[256, 96, 96]` — the
  per-pixel mask-embedding space the segmentation head decodes masks from (structural analogue of
  SAM's `fpn_2 [256, 64, 64]`).
- **Resolution matching:** bilinear `[256,96,96] → [256,64,64]`, channel-wise L2 normalization,
  then the identical deterministic cosine K=2 / nearest upsample / permutation-invariant
  mIoU-then-ARI as every Table-1 row.
- **Fair-integration flag:** none raised — a genuine dense feature map matched to the same grid;
  no head outputs / task logits used.

**Complete fixed-253 Table 1** (official RWTD-256 restricted to the 253 common IDs;
feature-probe permutation-invariant evaluator; grid 64×64; deterministic cosine K=2; seed 0):

| Rank | Source | Model ID | mIoU | ARI |
|---:|---|---|---:|---:|
| 1 | SAM2.1-small | `facebook/sam2.1-hiera-small` | 0.8901 | 0.8100 |
| 2 | DINOv3-vits16 | `facebook/dinov3-vits16-pretrain-lvd1689m` | 0.8660 | 0.7632 |
| 3 | SAM2.1-large | `facebook/sam2.1-hiera-large` | 0.8353 | 0.7255 |
| 4 | Mask2Former-swin-small | `facebook/mask2former-swin-small-coco-instance` | 0.8223 | 0.7109 |
| 5 | DINOv2-small | `facebook/dinov2-small` | 0.7487 | 0.5525 |
| 6 | CLIP ViT-B/32 | `openai/clip-vit-base-patch32` | 0.7068 | 0.4836 |
| 7 | RGB/Lab/Gabor | fixed 15-ch low-level | 0.6547 | 0.4037 |
| 8 | Random | fixed 32-ch Gaussian (seed 0) | 0.3300 | 0.0003 |

**Q022 default-SAM fixed-253** (official no-agg evaluator; full-256 reproduced *exactly*
— 0.16146/0.21832 — before restricting to validate GT construction): **0.16297 / 0.22063**.

---

## 4. Priority 2 — statistical support

Runner: `scripts/v4_paired_stats.py` · Output: `outputs/rebuttal/v4_stats/paired_stats.{json,csv}`
(paired, identical IDs, per-image preserved, 10,000 bootstrap resamples, seed 0).

### Family A — feature Table 1 (reference = SAM2.1-small, fixed-253, paired) — **Verified**
Every source is significantly below SAM2.1-small at 95% (all diff CIs exclude 0).

| vs SAM2.1-small | Δ mIoU [95% CI] | Cohen's dz | Δ ARI [95% CI] |
|---|---|---:|---|
| DINOv3 | +0.024 [+0.005, +0.043] | 0.16 | +0.047 [+0.015, +0.077] |
| SAM2.1-large | +0.055 [+0.030, +0.081] | 0.25 | +0.085 [+0.044, +0.126] |
| Mask2Former | +0.068 [+0.039, +0.098] | 0.29 | +0.099 [+0.055, +0.144] |
| DINOv2 | +0.141 [+0.117, +0.165] | 0.74 | +0.258 [+0.218, +0.296] |
| CLIP | +0.183 [+0.159, +0.208] | 0.94 | +0.326 [+0.287, +0.365] |
| RGB/Lab/Gabor | +0.236 [+0.210, +0.261] | 1.13 | +0.406 [+0.365, +0.448] |
| Random | +0.560 [+0.542, +0.577] | 3.81 | +0.810 [+0.779, +0.838] |

### Family B — proposal oracle gaps (RWTD full-256, official evaluator, paired) — **Verified**

| comparison | Δ mIoU [95% CI] | significant |
|---|---|---|
| final − core (repair gain) | +0.018 [+0.002, +0.037] | yes (small) |
| bank_upper − final (oracle gap) | +0.168 [+0.134, +0.202] | yes (large) |
| single_oracle − final | +0.124 [+0.089, +0.159] | yes |

Interpretation: the bank upper bound and even a single GT-selected proposal remain significantly
above the deployed method → remaining error is **commitment**, not evidence absence.

### Seed variance (learned proposal methods) — **Blocked (not synthesized)**
No seed-specific deployment runs exist on disk; the deployed acute-rescue run is a single run
whose metadata records no seed sweep. Training seed = 1337 (single). Per the rules, variance is
**not** fabricated. See MIQ (deployed bundles off-disk).

---

## 5. Priority 3 — proposal-method provenance — **Partial**

Recovered (reconstructed bundles `results/canonical_method_rerun_2026_07_24/artifacts/*_swinb_matched.pkl` + source):

| Method | Learner (class) | Features | Threshold / rule | Deployed bundle |
|---|---|---|---|---|
| simple proposal-selection baseline (medoid) | none (heuristic) | descriptor centrality | medoid singleton | n/a — **Verified** |
| learned one-proposal selector | HistGradientBoostingClassifier | 16-D | selector 0.30 | **Blocked (MIQ-07)** |
| grouping without repair (Stage-A core) | HistGB pair(10-D)+score(10-D); graph CC | pair_threshold 0.49 (dep. 0.44–0.46), adjacency_dilation 3 | connected components ≥ threshold | **Blocked (MIQ-01)** |
| grouping with repair (full) | + logistic switch (`logreg_balanced`) + HistGB gain | switch under `oracle_safe_winner` | switch positive ⇒ argmax gain | **Blocked (MIQ-03/04)** |
| best single proposal (GT) | oracle | — | GT-argmax single | **Verified** (per-image CSV) |
| best allowed combination (GT) | oracle | — | GT-argmax topk union | **Verified** (per-image CSV) |
| bank upper bound (GT) | oracle | — | GT-argmax over all candidates | **Verified** (per-image CSV) |

Reconstruction detail (class/schema/thresholds; **not** deployed hashes):

| Stage | Estimator | n_features | key thresholds |
|---|---|---|---|
| v3 pair/merge | HistGradientBoostingClassifier | 10 | pair_threshold 0.49 (deployed 0.44–0.46) |
| v3 component score | HistGradientBoostingRegressor | 10 | — |
| v4 single selector | HistGradientBoostingClassifier | 16 | selector 0.30 (exact) |
| v6 coverage | HistGB clf + reg | 20 | selector 0.62, tau_cov/area 0.12 |
| v8 partition | HistGB clf + reg | 26 | selector 0.30, tau_cov 0.08, tau_area 0.03, sep 0.30 |
| rescue switch | LogisticRegression (`logreg_balanced`) | — | verified from deployment summary.json |

Training: PTD-only, **seed 1337**, no benchmark labels. Counts (kept separate, never merged):
480 (RWTD Stage-A `ptd_learned`), 1600 (STLD Stage-A), 900/270/1800/160 (v3/v4/v6/v8). Swin-B
encoder SHA-256 `b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c` (verified).
min_area discrepancy flagged (16 px bank merge vs 24 readout), not merged.

### Provenance still missing → open question IDs
`MISSING_INFORMATION_QUESTIONS.md`:

| ID | Missing item |
|---|---|
| MIQ-01 | Deployed pair/merge learner bundle + SHA-256 |
| MIQ-02 | Proposal-bank generation (AMG/prompt settings, source roots, extraction cmd, checksum) |
| MIQ-03 | Repair-candidate dense generator, fallback, audit-cases manifest |
| MIQ-04 | Rescue gain-model bundle (`24855a18…`) |
| MIQ-05 | Deployed rescue training sample count |
| MIQ-06 | STLD-parallel encoder architecture + scene manifest/count |
| MIQ-07 | Single-selector serialized bundle/hash |
| MIQ-08 | CAID prediction artifacts (off-disk) |
| MIQ-09 | Default-SAM 253 qualitative source panel (numeric recovered) |
| MIQ-10 | ADE20K refined-crop manifest reconciliation (→ recommend removal) |

---

## 6. Priority 4 — RWTD operational failure audit — **Verified**

Runner: `scripts/v4_operational_audit.py` · Outputs: `outputs/rebuttal/v4_operational_audit/`
(`per_image_categories.csv`, `representative_cases.csv`, `representative_cases_contact_sheet.png`,
`audit_summary.json`).

- **Metric:** retained oracle per-image **permutation-invariant partition IoU** (mean 0.7642) —
  deliberately distinct from the no-agg headline 0.4611; declared, not conflated.
- **Precedence (fixed before counting):** SUCCESS → NO_SUITABLE_PROPOSAL →
  SINGLE_AVAILABLE_NOT_SELECTED → FRAGMENTS_MISGROUPED → WRONG_COMPLEMENTARY_SIDE →
  CORRECT_REGION_UNDERCOVERED → LOW_MARGIN_AMBIGUITY → RESIDUAL.
- **Thresholds:** T_GOOD 0.50, T_ARI_COHERENT 0.30, T_ARI_WRONGSIDE 0.10, T_BANK_FLOOR 0.50,
  T_MISS_MARGIN 0.15, T_UNDER_LOW 0.30, T_LOWMARGIN 0.05.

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

**Headline:** dominant failure (19.5%) is a *suitable single proposal available but not selected*;
only 0.8% are genuine evidence-absence → error is commitment. Zero residual → taxonomy is
exhaustive, not forced.

**Limitations note:** bank-availability categories (NO_SUITABLE_PROPOSAL,
SINGLE_AVAILABLE_NOT_SELECTED, FRAGMENTS_MISGROUPED) use the retained oracle per-image CSV, not
the original (empty) bank — reproducible from retained outputs but not re-derivable from the
bank. FRAGMENTS_MISGROUPED=0 is a precedence artifact (single-proposal misses counted first),
not a claim that fragment-grouping never fails.

---

## 7. Priority 5 — secondary experiments (retained / removed)

- **STLD — Partial.** Generator SAM2.1-small promptstyle bank; grouping `ptd_learned` Stage-A
  (no RWTD rescue), PTD/MPEG7, seed 1337; evaluator direct-foreground (all-200 0.6705/0.7249,
  common-182 0.7195/0.7791); bundle `ptd_learned_split.pkl`. **Blocked:** exact STLD-parallel
  encoder architecture + scene manifest/count (MIQ-06).
- **ADE20K refined crops — Removed (recommended).** Conflicting legacy populations (697 training
  vs 56 validation crops) cannot be cleanly reconciled and DeTexture/ADE20K is absent from
  `paper/`. Withhold the quantitative result rather than preserve an ambiguous experiment.
- **ControlNet — Verified (supplementary).** All-1742 partition-invariant Stage-A 0.6803/0.6039;
  SD1.5 + `controlnet-500`, 512px, UniPC 30 steps, guidance 7.5, seed 42. Retained claim only.
- **DeTexture — Verified (supplementary), not-in-paper.** Feature 0.7435/0.5532 rooted.

---

## 8. Priority 6 — one-command validation — **Verified**

`python scripts/v4_validate.py` → **16/16 checks passed** →
`outputs/rebuttal/v4_validation/reproducibility_report.{md,json}`. Validates artifact hashes,
re-derives Table 1 (fixed-253) and Table 2/3 (proposal) aggregates from retained per-image
outputs, and regenerates the paired-stats + operational-audit files from a clean process.
**Scope (stated in report):** proposal bank and learned bundles are off-disk and are NOT
regenerated end-to-end.

Re-derived Table 2/3 (proposal route, RWTD full-256, permutation-invariant per-image):
core 0.7458/0.6592 · final 0.7642/0.6804 · single-oracle 0.8880/0.8083 · bank-upper 0.9317/0.8597.

---

## 9. Key scientific findings

1. **Frozen-feature diagnostic generalizes across segmentation-oriented representations.** Adding
   Mask2Former (segmentation specialist) and DINOv3 leaves the ordering intact: strong frozen
   reps recover the texture partition; random collapses (ARI 0.0003). SAM2.1-small remains top,
   but the claim is *diagnostic*, not SAM-uniqueness.
2. **Error is commitment, not evidence absence.** bank_upper − final = +0.168 mIoU
   [+0.134, +0.202]; single-proposal oracle − final = +0.124. Operational audit: only 0.8% of
   images have no suitable proposal; 19.5% had a suitable single proposal that was not selected.
3. **Bigger ≠ better under the probe.** SAM2.1-large (0.8353) < SAM2.1-small (0.8901).

## 10. Failed / contradictory controls
None failed scientifically. One control **Blocked** (seed variance — no artifacts; not
synthesized). Reconstruction v6/v8 thresholds/decision surface diverge from deployed
(documented; not used as deployed identity).

---

## 11. Artifacts (all under `outputs/rebuttal/`) + scripts

| Artifact | Priority |
|---|---|
| `feature_probe_controls_rwtd_fixed253/` (+ `_dinov3`, `_addamodel`, `_mask2former`) | P1 |
| `default_sam_fixed253/eval.json` | P1/Q022 |
| `v4_stats/paired_stats.{json,csv}` | P2 |
| `v4_operational_audit/{per_image_categories.csv, representative_cases.csv, representative_cases_contact_sheet.png, audit_summary.json}` | P4 |
| `v4_validation/reproducibility_report.{md,json}` | P6 |

Scripts: `scripts/feature_clustering/run_fixed253_feature_controls.py`, `scripts/v4_paired_stats.py`,
`scripts/v4_operational_audit.py`, `scripts/v4_validate.py`.

Docs: `rebuttal/phase1/REBUTTAL_CONTROL_CENTER.md`, `rebuttal/phase1/SECTION_1_REBUTTAL_MANIFEST.md`,
`rebuttal/phase1/MISSING_INFORMATION_QUESTIONS.md`, `rebuttal/AUTHOR_RESPONSE_Q001-Q026.md`,
`rebuttal/ANSWERS_fixed253_reruns.md`.

## 12. Commit
**`b1e071de`** — "rebuttal V4: complete evidence + provenance package (P1-P6)" (30 files, +4396 lines).
No paper narrative modified.
