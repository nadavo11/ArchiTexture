# FINAL WRITER EVIDENCE PACKET

Verification-only audit of commit `5f5c7fdd`. No experiments were run; no results changed.
Every number below is traceable to a named on-disk artifact. Where a value is not verifiable it
is marked **Blocked** with the exact missing artifact — never estimated.

Two evaluator scales appear in this project and **must not be mixed**:
- **Official no-agg** (headline paper numbers, e.g. ArchiTexture RWTD mIoU 0.4645 / ARI 0.7013).
- **Permutation-invariant per-image "oracle" scale** (the diagnostic used for availability, the
  proposal paired-bootstrap, and the operational audit; e.g. final mIoU 0.7642). Every number in
  §1–§3 and §6 that is on the oracle scale is labelled as such.

---

## 1. Proposal-availability threshold — "a good single proposal exists on 95.7% of images"

**Verified.** Exact meaning:

| field | value |
|---|---|
| definition of "good" | the image's **best single proposal** reaches an mIoU floor |
| exact mIoU threshold | **≥ 0.50** (permutation-invariant per-image mIoU vs GT) |
| ARI involved? | **No.** ARI plays no part in this statistic |
| numerator | **245** images with `single_iou ≥ 0.5` |
| denominator | **256** images (full official RWTD-256, not common-253) |
| value | 245 / 256 = **0.9570** |
| source artifact | `outputs/rebuttal/proposal_bank_recoverability/oracles_rwtd_full256/rwtd_proposal_oracles_per_image.csv`, column `single_iou` |
| code path | `scripts/campaign/final_campaign.py` → `exp4()` → `cov("single_iou", 0.5)`; written to `results/proposal_availability/threshold_coverage.csv` (row `best_single`, `frac_ge_0.5`) |

Companion verified values (same column, same denominator): mean best-single mIoU **0.888**;
`≥0.7` = 232/256 = **0.9062**; `≥0.9` = 179/256 = **0.6992**.

**Writer-safe phrasing:** "On 95.7% of RWTD images (245/256) at least one single proposal reaches
mIoU ≥ 0.5 against the ground-truth partition (permutation-invariant per-image evaluator)."

---

## 2. Complete operational-failure table (sums to exactly 100%)

**Canonical = campaign Exp 6** (`results/failure_audit/category_summary.csv`, n = 256, oracle
scale, T = 0.5). SUCCESS is terminal (`final_iou ≥ 0.5`); categories 1–7 are assigned by
precedence only to non-success images. Source rules: `scripts/campaign/final_campaign.py:_classify`.

| # (precedence) | Category | Count | % | Operational rule (T=0.5) |
|---|---|---|---|---|
| terminal | SUCCESS | 204 | 79.69% | `final_iou ≥ 0.5` |
| 1 | NO_SUITABLE_CANDIDATE | 2 | 0.78% | `upper_iou < 0.5` (best of entire finite candidate family below floor) |
| 2 | GOOD_SINGLE_NOT_SELECTED | 44 | 17.19% | `single_iou ≥ 0.5` and `final_iou < 0.5` |
| 3 | FRAGMENTS_GROUPING_FAILS | 5 | 1.95% | `component_iou ≥ 0.5`, `single_iou < 0.5`, `final_iou < 0.5` |
| 4 | CORRECT_GROUPING_UNDERCOVERAGE | 0 | 0.00% | `core_ari ≥ 0.30` and `(final−core) ≥ 0.05` |
| 5 | REPAIR_MADE_WORSE | 1 | 0.39% | `final_iou < core_iou − 0.05` |
| 6 | WRONG_CHOICE_AVAILABLE | 0 | 0.00% | `(upper−final) ≥ 0.15` and none of 2–5 (residual bucket) |
| 7 | LOW_MARGIN_AMBIGUITY | 0 | 0.00% | deployed `decision_margin < 0.05` and none above |
| | **Total** | **256** | **100.00%** | |

**Where the missing 2.3% lives:** the widely-quoted "79.7 + 17.2 + 0.8 = 97.7%" omits the two
small non-zero buckets — **FRAGMENTS_GROUPING_FAILS (5 images, 1.95%)** and **REPAIR_MADE_WORSE
(1 image, 0.39%)**. 1.95 + 0.39 = 2.34 ≈ the missing 2.3%. All eight categories together = 256/256.

**Reconciliation with the earlier V4-P4 audit (do not mix):** `scripts/v4_operational_audit.py`
(`outputs/rebuttal/v4_operational_audit/audit_summary.json`) uses a **stricter** SUCCESS =
`final_iou ≥ 0.5` **and** the prediction is on the coherent side, giving SUCCESS 195 (76.17%),
SINGLE_AVAILABLE_NOT_SELECTED 50 (19.53%), WRONG_COMPLEMENTARY_SIDE 6 (2.34%),
CORRECT_REGION_UNDERCOVERED 2 (0.78%), NO_SUITABLE_PROPOSAL 2 (0.78%), LOW_MARGIN 1 (0.39%).
Nine mIoU-passing-but-wrong-side images move out of SUCCESS. **Use Exp 6 (79.7%) as the paper
number**; both are reproducible from the same retained oracle CSV.

---

## 3. Exact statistical comparisons involving the repair method

All on the **oracle per-image scale**, n = 256, 10,000 paired bootstrap replicates, seed 0.
Source: `results/statistics/proposal_bootstrap_summary.csv`. "Crosses zero" = 95% CI includes 0.

| A | B | metric | mean(A) | mean(B) | A − B | 95% CI | crosses 0? | conclusion |
|---|---|---|---|---|---|---|---|---|
| repair (final) | no-repair (core) | mIoU | 0.7642 | 0.7458 | **+0.0184** | [+0.0022, +0.0371] | no | supported: repair > no-repair on mIoU |
| repair (final) | no-repair (core) | ARI | 0.6804 | 0.6592 | **+0.0212** | [+0.0020, +0.0427] | no | supported: repair > no-repair on ARI |
| repair (final) | simple medoid-single | mIoU | 0.7642 | 0.7364 | **+0.0278** | [−0.0153, +0.0696] | **yes** | **not established** on mIoU |
| repair (final) | simple medoid-single | ARI | 0.6804 | 0.5166 | **+0.1638** | [+0.1059, +0.2211] | no | supported: repair > medoid on ARI |
| repair (final) | agglomerative grouping | mIoU | 0.7642 | 0.7811 | **−0.0169** | [−0.0593, +0.0249] | **yes** | **not established**; point estimate favours agglomerative |
| repair (final) | agglomerative grouping | ARI | 0.6804 | 0.5896 | **+0.0907** | [+0.0345, +0.1470] | no | supported: repair > agglomerative on ARI |
| repair (final) | learned single-selector | mIoU | 0.7642 | 0.6993 | **+0.0649** | [+0.0234, +0.1056] | no | supported on mIoU |
| repair (final) | learned single-selector | ARI | 0.6804 | 0.5409 | **+0.1395** | [+0.0863, +0.1919] | no | supported on ARI |
| best single-proposal oracle | repair (final) | mIoU | 0.8880 | 0.7642 | **+0.1238** | [+0.0893, +0.1594] | no | headroom above repair (diagnostic) |
| best single-proposal oracle | repair (final) | ARI | 0.8083 | 0.6804 | **+0.1280** | [+0.0864, +0.1708] | no | headroom above repair (diagnostic) |
| best finite-family (upper) | repair (final) | mIoU | 0.9317 | 0.7642 | **+0.1675** | [+0.1348, +0.2024] | no | ceiling above repair (diagnostic) |
| best finite-family (upper) | repair (final) | ARI | 0.8597 | 0.6804 | **+0.1793** | [+0.1380, +0.2224] | no | ceiling above repair (diagnostic) |

Full-sentence forms (replacing "medoid +0.028" / "agglomerative −0.017" / "all significant"):
- "Grouping with repair minus grouping without repair has a mean mIoU difference of **+0.0184**,
  95% CI **[+0.0022, +0.0371]** (excludes zero), and a mean ARI difference of **+0.0212**, 95% CI
  **[+0.0020, +0.0427]**."
- "Grouping with repair minus the simple medoid-single baseline has a mean mIoU difference of
  **+0.0278**, 95% CI **[−0.0153, +0.0696]**, which **crosses zero** — no mIoU advantage is
  statistically established; on ARI the difference is **+0.1638**, 95% CI **[+0.1059, +0.2211]**."
- "Grouping with repair minus agglomerative grouping has a mean mIoU difference of **−0.0169**,
  95% CI **[−0.0593, +0.0249]** (crosses zero; point estimate favours agglomerative); on ARI it is
  **+0.0907**, 95% CI **[+0.0345, +0.1470]**."

**Grouping with repair vs TextureSAM:**
- Oracle-scale paired bootstrap = **Blocked** (no retained per-image TextureSAM RWTD CSV; SF-02 /
  §5). Not computed.
- Official-evaluator comparison **does exist at the full-method level** in the camera-ready deck:
  ArchiTexture RWTD mIoU **0.4645** vs TextureSAM **0.4684** (ours marginally lower on mIoU), with
  the stated significant gain being **ΔARI +0.099, 95% CI [0.072, 0.127]** on 426 overlapped GT
  instances (`presentation/camera_ready.html`). The writer should cite that number **only** with
  its own machine-readable source; this packet confirms its **direction** (ARI gain, no mIoU claim)
  is consistent with the oracle-scale results above. The exact 0.099 interval's per-instance CSV is
  not linked in this snapshot → **verify source before use** (see §5).

**Bottom line:** every repair advantage that is statistically established is on **ARI**. On **mIoU**
repair is established only against no-repair and the learned single-selector — **not** against the
simple/agglomerative no-learning grouping baselines.

---

## 4. Verified baseline inventory

Source: `results/proposal_baselines/summary.csv` (common-253 scale) and `report.md`.

| Paper-facing name | Internal name | Role | Status | mIoU | ARI | Artifact | If blocked |
|---|---|---|---|---|---|---|---|
| Medoid single proposal | `proposal_medoid_single` | no-learning single | **Verified** | 0.4673 | 0.5087 | proposal_baselines/{summary,per_image}.csv | — |
| Affinity-threshold CC | `affinity_threshold_cc` | no-learning grouping | **Verified** | 0.4664 | 0.3089 | same | — |
| Spectral bipartition | `spectral_bipartition` | no-learning grouping | **Verified** | 0.4339 | 0.5948 | same | — |
| Agglomerative bipartition | `agglomerative_bipartition` | no-learning grouping (= requested F4) | **Verified** | 0.4354 | 0.5898 | same | — |
| Greedy similarity merge | `greedy_similarity_merge` | no-learning grouping | **Verified** | 0.4442 | 0.5197 | same | — |
| Largest valid proposal | `F1_largest_valid_proposal` | no-learning single | **Blocked** | — | — | — | per-proposal geometry (area) off-disk; bank empty (MIQ-02) |
| Most-balanced proposal | `F2_most_balanced_proposal` | no-learning single | **Blocked** | — | — | — | per-proposal geometry off-disk (MIQ-02) |
| Texture-homogeneity proposal | `F3_texture_homogeneity` | no-learning single | **Blocked** | — | — | — | per-proposal descriptors off-disk (MIQ-02) |
| Linear proposal selector | `F5_linear_selector` | simple-learning single | **Blocked** | — | — | — | bank + PTD encoder + bundle off-disk (MIQ-01/02/06/07) |
| Small MLP selector | `F6_small_mlp_selector` | simple-learning single | **Blocked** | — | — | — | bank + encoder + bundle off-disk (MIQ-01/02/06/07) |

**Resolving the apparent contradiction:** the "five verified" baselines are five **pre-existing
generic-bank no-learning** baselines (medoid, affinity-CC, spectral, agglomerative, greedy). Exactly
one of them — agglomerative bipartition — satisfies the campaign's requested **F4**. The six
baselines the campaign newly *requested* (F1, F2, F3, F5, F6, plus F4) are **not all** runnable:
**F4 is covered**, but **F1/F2/F3/F5/F6 are Blocked** because they need per-proposal geometry or the
learned selector, both of which depend on the off-disk proposal bank/encoder/bundle. So: 5 verified
baselines exist and are usable; of the specifically requested F-series, only F4 is available.

---

## 5. Incorrect-claim scan

Scope searched: `rebuttal/**`, `presentation/*.html`, `results/**` (md/csv/json), `*.tex` (none
present in tree). Findings and dispositions:

| Phrase / claim | File | Line | Status | Required correction |
|---|---|---|---|---|
| "all headline diffs significant at 95%" | rebuttal/phase1/REBUTTAL_CONTROL_CENTER.md | 15 | **Incorrect (fixed)** | Feature diffs all sig; two proposal mIoU diffs are NOT sig (SF-02). Corrected to say so. |
| "all headline diffs significant at 95%" | rebuttal/phase1/V4_FINAL_CODING_REPORT.md | 47 | **Incorrect (fixed)** | Same; corrected + banner added. |
| "76.2% success … single-available-not-selected (19.5%)" as *the* P4 result | rebuttal/phase1/REBUTTAL_CONTROL_CENTER.md | 18 | **Superseded (annotated)** | Canonical writer number is Exp 6 = 79.7% / 17.2%; V4-P4 is the stricter-success variant. Annotated. |
| "76.2% … (19.5%)" | rebuttal/phase1/V4_FINAL_CODING_REPORT.md | 50 | **Superseded (annotated)** | Same annotation. |
| "every gap significant at 95%" (scoped to **feature** family) | rebuttal/phase1/FINAL_EXPERIMENT_CLOSURE_REPORT.md | 43 | **Correct as written** | In-scope: all 8 feature gaps vs SAM-small ARE significant. No change. |
| DeTexture ADE20K listed as "support" evidence row | presentation/camera_ready.html | 433 | **Flag for writer** | Per SF-07 quantitative ADE20K is REMOVED; writer must drop this row or mark it qualitative-only. Not auto-edited (writing agent owns the deck). |
| "ΔARI +0.099 [0.072, 0.127] … significant" (TextureSAM) | presentation/camera_ready.html | 460 | **Consistent; verify source** | Direction correct (ARI gain, no mIoU claim). Writer must attach the per-instance CSV before citing the exact interval. |

No instances found of: "repair improves/best on mIoU", "proposal combination strongly improves
mean IoU", "proposal/evidence absence is common/dominant", "assembly is the dominant failure", or
"unique to SAM" (all SAM references are explicitly framed as *not* unique). Corrections applied to
the two tracking docs before commit; see §Documentation.

---

## 6. Final experiment status table

| ID | Experiment | Status | Main result | Exact artifact | Paper use | Remaining blocker |
|---|---|---|---|---|---|---|
| 1 | Second segmentation-model control (Mask2Former) | **Verified** | mIoU 0.8223 / ARI 0.7109; LOWER than SAM2.1-small (valid matched comparison) | results/feature_controls/segmentation_model_control/summary.json | Table 1 row + "not unique to SAM" | — |
| 2a | Feature statistics (fixed-253) | **Verified** | all 8 gaps vs SAM-small significant; dz 0.16→3.81 | results/statistics/feature_bootstrap_summary.csv | Table 1 CIs | — |
| 2b | Proposal statistics | **Verified** | repair>no-repair (mIoU+ARI); repair NOT sig>simple/agglo grouping on mIoU; ARI edge sig | results/statistics/proposal_bootstrap_summary.csv | method claim (narrowed to ARI) | TextureSAM oracle-scale paired: Blocked |
| 3 | Supervision scaling | **Blocked** | not run; no variance synthesized | results/supervision_scaling/report.md | omit / open item | bank+encoder+bundle off-disk (MIQ-01/02/06/07) |
| 4 | Proposal availability | **Partially verified** | good single exists 245/256=95.7% (mIoU≥0.5) | results/proposal_availability/threshold_coverage.csv | availability claim | — |
| 4b | Top-k (k∈{1,3,5,10}) availability | **Blocked** | only fixed top-k union retained | results/proposal_availability/topk_curve.csv | omit curve | ranked per-proposal scores off-disk |
| 5 | Baseline suite | **Partially verified** | 5 no-learning baselines Verified (§4); F1/2/3/5/6 Blocked | results/proposal_baselines/summary.csv | baseline comparison | per-proposal geometry + learned selector off-disk |
| 6 | Operational failure audit | **Verified** | SUCCESS 79.7%; commitment 17.2%; absence 0.8% (full table §2) | results/failure_audit/category_summary.csv | failure analysis | — |
| 7 | STLD | **Verified (RETAIN)** | recompute matches reported <5e-3 (all-200 0.6548/0.7036) | results/stld/verified_summary.json | secondary experiment | encoder arch + scene manifest off-disk (MIQ-06) → Accepted limitation |
| 8 | ADE20K | **Removed** | populations irreconcilable; not in paper | results/ade20k/DECISION.md | REMOVE quantitative | (removal is the decision) |
| J | Proposal provenance | **Partially verified** | classes/dims/thresholds/training recovered; deployed bundles off-disk | results/proposal_provenance/METHOD_PROVENANCE.md | Method section (functional only) | deployed bundles (MIQ-01/04/07) |
| K | One-command reproduction | **Verified** | PASS 18/18 | artifact/REPRODUCTION_REPORT.md | reproducibility statement | — |

---

## Claims the paper may make

Each with exact support, CI where available, artifact, and target section.

1. **Frozen SAM features recover the RWTD texture partition strongly under the fixed clustering
   test.** SAM2.1-small mIoU **0.8901** / ARI **0.8100** (fixed-253); random collapses to ARI
   **0.0003**. Source: `results/statistics/feature_bootstrap_summary.csv`. → Table 1 / features.
2. **This accessibility is not unique to SAM.** DINOv3 0.8660/0.7632, Mask2Former 0.8223/0.7109,
   DINOv2 0.7487/0.5525, CLIP 0.7068/0.4836 all sit far above random. Source: same. → Table 1 text.
3. **The larger SAM performs below the smaller SAM under this diagnostic.** SAM2.1-large 0.8353 <
   SAM2.1-small 0.8901 (mIoU); paired diff significant, dz 0.254. Source: same. → Table 1 note.
4. **A suitable single proposal is available on 95.7% of images** (245/256) at mIoU ≥ 0.5,
   permutation-invariant per-image evaluator. Source:
   `results/proposal_availability/threshold_coverage.csv`. → proposal analysis.
5. **Complete proposal absence is rare** — 0.8% (2/256) have no finite-family candidate ≥ 0.5.
   Source: `results/failure_audit/category_summary.csv`. → failure analysis.
6. **Automatic selection/commitment accounts for the largest failure share** — 17.2% (44/256)
   GOOD_SINGLE_NOT_SELECTED. Source: same. → failure analysis.
7. **Repair improves ARI relative to grouping without repair** — ΔARI **+0.0212**, 95% CI
   **[+0.0020, +0.0427]** (also ΔmIoU +0.0184 [+0.0022, +0.0371]). Source:
   `results/statistics/proposal_bootstrap_summary.csv`. → method / ablation.
8. **Repair has no statistically established mIoU advantage over the simple/agglomerative
   no-learning grouping baselines** — medoid ΔmIoU +0.0278 [−0.0153, +0.0696]; agglomerative
   ΔmIoU −0.0169 [−0.0593, +0.0249]; both ARI diffs positive & significant. Source: same. → method
   framing (advantage is coherence/ARI).
9. **STLD is retained as a separate secondary experiment** (all-200 mIoU 0.6548 / ARI 0.7036;
   common-182 0.7196/0.7731; recompute matches reported <5e-3). Source:
   `results/stld/verified_summary.json`. → secondary results (note encoder-arch open).
10. **ADE20K quantitative results are removed.** Source: `results/ade20k/DECISION.md`. → scope note.
11. **The released-output reproduction command passes 18/18 checks** —
   `python reproduce_main.py --config configs/wacv_main.yaml`. Source:
   `artifact/REPRODUCTION_REPORT.md`. → reproducibility statement.

---

## Claims the paper must not make

- Repair improves mIoU **significantly** over simple grouping. (Contradicted: §3, SF-02.)
- Repair is **universally** better than simple grouping. (Only ARI is established.)
- Proposal **assembly is always necessary**. (Best single ≥0.5 on 95.7%; §1/§4.)
- **Evidence absence is a major failure source**. (Only 0.8%; §2.)
- SAM **uniquely** preserves texture structure. (Four other frozen reps recover it; §6 / claim 2.)
- **One unchanged** proposal method works across datasets. (RWTD uses a repair stage; STLD is a
  distinct no-repair direct-foreground pipeline; §Exp7.)
- **Supervision scaling was completed.** (Blocked; §3, SF-03.)
- **The top-k curve was completed.** (Blocked; §4b, SF-06.)
- **ADE20K quantitative validation was verified.** (Removed; §Exp8, SF-07.)
- **All proposal learners are fully reproducible.** (Deployed bundles off-disk; §J, MIQ-01/04/07.)

---

## Reproduction confirmation
See §Reproduction in this commit's report and `artifact/REPRODUCTION_REPORT.md`: **PASS 18/18**,
matches commit `5f5c7fdd` (no output changes). Command: `python reproduce_main.py --config
configs/wacv_main.yaml`.

## Remaining author-input items
MIQ-01 … MIQ-10 — see `AUTHOR_INPUT_REQUEST.md`.
