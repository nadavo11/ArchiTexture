# FINAL EXPERIMENT CLOSURE REPORT — WACV campaign

Date: 2026-07-27 · Branch: `rebuttal/algorithm-variant-audit`
Status vocabulary: **Verified / Failed / Blocked / Rerun required / Author input required.**
Rule: never "Verified" unless the number **and** its implementation are traceable. Nothing here
is synthesized; every number links to an on-disk artifact.

One-command reproduction: `python reproduce_main.py --config configs/wacv_main.yaml` → **PASS 18/18**.
Runnable-experiment driver: `python scripts/campaign/final_campaign.py all`.

---

## 0. Feasibility gate (why some experiments are Blocked)
The deployed **proposal bank** (`strict_ptd_v11_multibank/overnight_multibank_promptstyle_fixed/`)
is an **empty directory** on disk; the **PTD encoder ckpt** and **learned bundles** are REDACTED /
off-disk (MIQ-01/02/06/07). Their **derived per-image CSVs are retained** (oracle, generic
baselines, learned-selector, deployed audit), so score-level analyses reproduce, but anything that
must re-invoke the bank/encoder (retraining, per-proposal geometry, ranked top-k) is Blocked. Per
campaign rules, these are recorded as Blocked — not emulated with fabricated inputs.

---

## Experiment-by-experiment

### Exp 1 — Second frozen segmentation-model control — **Verified**
- **Purpose:** test whether texture-partition accessibility extends beyond SAM to another frozen
  segmentation representation.
- **Model:** `facebook/mask2former-swin-small-coco-instance` (segmentation specialist; frozen;
  redistributable). Tensor `pixel_decoder_last_hidden_state [256,96,96]`, before the seg head.
- **Command:** `python scripts/feature_clustering/run_fixed253_feature_controls.py --sources
  mask2former --output-dir outputs/rebuttal/feature_probe_controls_rwtd_fixed253_mask2former`
- **Matched procedure:** same 253 images, bilinear→64×64, per-location L2, identical cosine K=2,
  identical nearest resize + label matching + mIoU/ARI evaluator.
- **Result:** mIoU **0.8223**, ARI **0.7109** (n=253). Reference SAM2.1-small 0.8901/0.8100.
- **Interpretation:** **LOWER** (valid comparison). Accessibility extends to a segmentation
  specialist but is weaker than SAM2.1-small under the fixed diagnostic. → **SF-01** (claim = accessibility, not SAM-uniqueness).
- **Files:** `results/feature_controls/segmentation_model_control/{per_image.csv,summary.json,config.yaml,run.log}`
- **Paper destination:** Table 1 row.

### Exp 2 — Paired statistics — **Verified** (one paired test Blocked)
- **Purpose:** uncertainty + paired comparisons for headline results.
- **Command:** `python scripts/campaign/final_campaign.py exp2` (10,000 boot, seed 0).
- **Feature family (vs SAM2.1-small, fixed-253):** every gap significant at 95%. dz ranges 0.16
  (dinov3) → 3.81 (random). mIoU means: sam-s 0.8901, dinov3 0.8660, sam-l 0.8353, mask2former
  0.8223, dinov2 0.7487, clip 0.7068, rgb-lab-gabor 0.6547, random 0.3300.
- **Proposal family (RWTD-256, per-image oracle scale):**
  - repair > no-repair: mIoU +0.0184 [+0.002,+0.037]✔, ARI +0.0212 [+0.002,+0.043]✔
  - single-oracle > repair: mIoU +0.1238 [+0.089,+0.159]✔
  - best-combination(upper) > repair: mIoU +0.1675 [+0.135,+0.202]✔
  - repair vs learned-single-selector: mIoU +0.065✔, ARI +0.140✔
  - **repair vs simple medoid-single: mIoU +0.028 [−0.015,+0.070] — NOT significant** (ARI +0.164✔)
  - **repair vs agglomerative bipartition: mIoU −0.017 [−0.059,+0.025] — NOT significant, negative** (ARI +0.091✔)
- **Interpretation / failure interpretation:** the learned method's edge over no-learning grouping
  is **ARI (coherence), not mIoU (overlap)**. → **SF-02** (narrow the claim). **BLOCKED:**
  repair-vs-TextureSAM paired test — no retained per-image TextureSAM RWTD CSV.
- **Files:** `results/statistics/{feature_bootstrap_summary.csv,proposal_bootstrap_summary.csv,
  paired_differences.csv,bootstrap_distributions.npz,bootstrap_config.yaml,statistics_report.md}`

### Exp 3 — Proposal supervision scaling — **Blocked**
- **Purpose:** is the proposal method data-hungry?
- **Blocked:** bank empty + encoder ckpt + bundle + per-scene supervision off-disk (MIQ-01/02/06/07).
  No runs, **no variance synthesized**. → **SF-03/SF-04**.
- **Files:** `results/supervision_scaling/report.md` (block record + unblock recipe).
- **Paper destination:** open item / omit until unblocked.

### Exp 4 — Proposal-bank availability — **Partial (Verified where computable)**
- **Command:** `python scripts/campaign/final_campaign.py exp4`
- **Coverage (fraction of images whose best candidate ≥ mIoU threshold):**
  | source | mean mIoU | ≥0.5 | ≥0.7 | ≥0.9 |
  |---|---|---|---|---|
  | best single | 0.888 | 0.957 | 0.906 | 0.699 |
  | best graph group | 0.686 | 0.895 | 0.422 | 0.207 |
  | best finite family | 0.932 | 0.992 | 0.973 | 0.840 |
- **Interpretation:** a good single proposal usually exists (95.7% ≥0.5); graph grouping mostly
  adds ARI coherence, not single-image mIoU ceiling; assembly is useful for a subset, not broadly
  necessary. **BLOCKED:** top-k k∈{1,3,5,10} ranked curve (ranked per-proposal scores not retained)
  → **SF-06**.
- **Files:** `results/proposal_availability/{per_image_availability.csv,threshold_coverage.csv,
  candidate_family_summary.csv,topk_curve.csv,coverage_curve.pdf,topk_curve.pdf,report.md}`

### Exp 5 — Final baseline suite — **Partial**
- **Built & Verified (no-learning grouping, 253):** medoid-single 0.467/0.503, affinity-cc
  0.466/0.309, spectral-bipartition 0.434/0.595, agglomerative-bipartition 0.435/0.590,
  greedy-merge 0.444/0.520 (mIoU/ARI).
- **Blocked:** F1 largest / F2 balanced / F3 texture-homogeneity (per-proposal geometry off-disk);
  F5 linear / F6 MLP selector (bank+encoder+bundle off-disk). "Capacity-alone" test unavailable →
  **SF-05**.
- **Files:** `results/proposal_baselines/{per_image.csv,summary.csv,report.md}`

### Exp 6 — RWTD operational failure audit — **Verified**
- **Command:** `python scripts/campaign/final_campaign.py exp6` (precedence taxonomy; SUCCESS
  terminal at final≥T; T=0.5 primary, 0.7 sensitivity; margin from deployed decision_margin).
- **Counts (T=0.5, n=256):** SUCCESS 79.7%, GOOD_SINGLE_NOT_SELECTED 17.2%,
  FRAGMENTS_GROUPING_FAILS 2.0%, NO_SUITABLE_CANDIDATE 0.8%, REPAIR_MADE_WORSE 0.4%,
  others 0%.
- **Conclusion:** error is **commitment, not evidence absence** (0.8% no-candidate vs 17.2%
  good-single-not-selected). Rule-based; human column provided but unfilled (author step). →
  **SF-09** (diagnostic scale).
- **Files:** `results/failure_audit/{per_image_categories.csv,category_summary.csv,
  threshold_sensitivity.csv,visual_audit.csv,category_plot.pdf,qualitative_panel.pdf,report.md}`

### Exp 7 — STLD verification — **Verified (encoder-arch Blocked) → RETAIN**
- **Command:** `python scripts/campaign/final_campaign.py exp7`
- **Result:** 200 masks on disk; recomputed all-200 mIoU from per-image = reported (all-200
  0.6548/0.7036; common-182 0.7196/0.7731) to <5e-3. Generator/grouping/evaluator/split Verified.
- **Blocked:** encoder architecture + scene manifest (MIQ-06) → **SF-08** (disclosure gap).
- **Decision:** **RETAIN** as verified secondary result, disclose encoder-arch open.
- **Files:** `results/stld/{verified_manifest.csv,verified_summary.json,config.yaml,provenance.md}`

### Exp 8 — ADE20K decision — **REMOVE (quantitative)**
- **Command:** `python scripts/campaign/final_campaign.py exp8`
- **Finding:** two retained populations (unified 56-crop mIoU 0.519/ARI 0.264 vs paper_repro
  validation partition) do not reconcile without the off-disk crop manifest (MIQ-10); not cited
  in the paper.
- **Decision:** **REMOVE FROM PAPER** (quantitative); optional qualitative supplement only. →
  **SF-07**. No fresh run launched (no-target-tuning rule).
- **Files:** `results/ade20k/{populations.csv,AUDIT.md,DECISION.md}`

### J — Proposal-method provenance — **Partial (Verified functional; deployed bundles Blocked)**
- Estimator classes, feature dims, thresholds, PTD-only seed-1337 training, evaluators, and exact
  prediction artifacts recovered. Deployed serialized bundles + bank generation + encoder Blocked
  (MIQ-01..07). Source implementation NOT substituted as deployed identity.
- **Files:** `results/proposal_provenance/{METHOD_PROVENANCE.md,method_provenance.csv,missing_fields.csv}`

### K — One-command reproduction — **Verified (PASS 18/18)**
- `python reproduce_main.py --config configs/wacv_main.yaml` → validates artifacts+hashes,
  recomputes Table 1/2/3 + paired intervals + failure-audit, records blocked items. No retraining.
- **Files:** `artifact/results/{table1_feature_clustering.csv,table2_proposal_availability.csv,
  table3_automatic_methods.csv,bootstrap_intervals.csv,supervision_scaling.csv,failure_audit.csv}`,
  `artifact/REPRODUCTION_REPORT.md`, `configs/wacv_main.yaml`.

---

## Consolidated answers to the required final-response items
1–8. **Experiments / commands / configs / numbers / intervals / effect sizes / failed & contradictory findings / reruns:** above + `results/*/`. Reruns: exp2 report text corrected once after CI computation surfaced the two non-significant mIoU comparisons (implementation-error correction, documented — no post-hoc tuning of numbers).
9. **Supervision-scaling conclusion:** Blocked; cannot conclude (SF-03).
10. **Availability conclusion:** a good single proposal usually exists (95.7% ≥0.5); assembly helps a subset, mostly via ARI.
11. **Baseline conclusion:** no built baseline beats the full method on ARI; on mIoU the method does not significantly beat simple grouping (SF-02); F5/F6 capacity test Blocked.
12. **Failure-audit conclusion:** commitment error dominates (17.2%), evidence absence rare (0.8%).
13. **STLD:** RETAIN (encoder-arch open).
14. **ADE20K:** REMOVE quantitative.
15. **Provenance recovered:** estimator classes / feature dims / thresholds / training source+seed / evaluators / prediction artifacts.
16. **Provenance missing:** deployed bundles + bank gen + encoder arch (MIQ-01..07).
17. **One-command reproduction:** PASS 18/18.
18. **Scientific flags:** SF-01..SF-09 (`SCIENTIFIC_FLAGS.md`).
19. **Open questions:** MIQ-01..MIQ-10 (`MISSING_INFORMATION_QUESTIONS.md`).
20. **Files changed:** see commit.
21. **Commit hash:** recorded at commit time (below / in git log).

## Experiment-freeze gate
Second seg-control ✔ · paired intervals ✔ · supervision scaling **Blocked/recorded** · availability
**Partial (k-curve blocked)** · baseline suite **Partial (F1–3/F5–6 blocked)** · operational audit ✔ ·
STLD decision ✔ (RETAIN) · ADE20K decision ✔ (REMOVE) · provenance documented ✔ · one-command
reproduction ✔. Remaining opens are all **Author-input-required** (MIQ) or formally accepted as
paper limitations. **Do not run further experiments** except for a confirmed bug, a factual error
in a published number, or a mandatory reviewer request unanswerable from this campaign.
