# MISSING_INFORMATION_QUESTIONS

Precise questions for information that is **not recoverable from this snapshot** and requires
the original authors' off-disk artifacts. Each item names the exact blocking artifact and the
method/table it blocks. Nothing here was resolved by silently selecting a plausible
implementation. Status vocabulary: **Author input required** unless noted.

> Final-campaign update (2026-07-27): these items now also block Exp 3 (supervision scaling),
> Exp 5 F1/F2/F3/F5/F6 (baselines), and the Exp 4 top-k curve. See
> `FINAL_EXPERIMENT_CLOSURE_REPORT.md` and `SCIENTIFIC_FLAGS.md` (SF-03/04/05/06).

| ID | Question | Blocking artifact | Blocks | Status |
|---|---|---|---|---|
| MIQ-01 | Serialized bundle + SHA-256 of the **deployed pair/merge learner** that produced the retained RWTD core masks | `margin_guard_sweep_swin256/margin_0p0/masks` empty; producer config absent | Table 2/3 pair-model identity (class known = HistGB, *producer* unverified) | Author input required |
| MIQ-02 | Exact **proposal-bank generation**: AMG/prompt-grid settings, source-root list, extraction command, and final bank checksum | `strict_ptd_v11_multibank/overnight_multibank_promptstyle_fixed` empty on disk | Sections 4–5, Tables 2–3 (frozen evidence not independently regenerable) | Author input required |
| MIQ-03 | **Repair-candidate dense generator**, fallback, and audit-cases candidate manifest | `--v9-masks-root` dir empty; run args not retained | optional-repair method, Figure 1, best-combination provenance | Author input required |
| MIQ-04 | Serialized **rescue gain model** bundle (`24855a18…`) | bundle absent (training default only) | repair gain-model identity/params | Author input required |
| MIQ-05 | **Deployed rescue training sample count** | not recorded in deployment metadata; paper "256" = image size (`s256`), not count | supervision disclosure | Author input required |
| MIQ-06 | **STLD-parallel encoder architecture** + STLD scene manifest/count | encoder **CHECKPOINT RECOVERED** (`ptd_encoder_swinb_pre_ring.pt`, sha256 `b0247179…dde3c`, verified 2026-07-27); only encoder **architecture description** + STLD scene manifest remain | STLD full spec (Priority 5) | **Partially closed** (ckpt recovered; arch/manifest open) |
| MIQ-07 | Serialized **single-selector** bundle/hash | deployment `summary.json:ptd_checkpoint` redacted | Section 5 reproducibility (class + 16-D schema recovered from reconstruction) | Author input required |
| MIQ-08 | **CAID** prediction artifacts (masks/CSVs) | `caid_eval_20260313` off-disk | CAID appendix verification | Author input required |
| MIQ-09 | Retained **default-SAM qualitative source panel** for the 253 comparator | numeric now recovered; viz not retained | Figure source panel (Q022) | Rerun required (render) |
| MIQ-10 | **ADE20K refined-crop manifest reconciliation** (697 training vs 56 validation crops) | conflicting legacy populations | ADE20K quantitative result | **Recommend removal** (see manifest §P5) |

## Recovered-at-reconstruction (NOT deployed) — usable only with the caveat above
The `results/canonical_method_rerun_2026_07_24/artifacts/*_swinb_matched.pkl` bundles are
**faithful reconstructions** (v3/v4 faithful; v6/v8 thresholds/decision surface diverge —
`BUNDLE_RECONSTRUCTION_FINDINGS.md`). They yield the estimator class, feature dimension, and
thresholds below, but are **not** the deployed serialized artifacts (different hashes):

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
encoder hash `b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c` (verified).
