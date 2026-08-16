# Phase-2 writing evidence pack

**Audit date:** 2026-08-16 · **Branch:** `gal-artifact-verification` · **Base HEAD:** `10be60aa`

Every statement below is traceable to a command I ran or a file I read during this audit. Where a
number could not be sourced, it is marked NOT VERIFIED rather than reconstructed.

## Two conflicts to resolve before you write

1. **`WRITING_FIRST_PASS_CODING_AUDIT_REQUESTS.md` does not exist.** Not in this worktree, not in the
   sibling worktree, not on any branch, not anywhere on this machine. No file in the repository
   contains the string `[CODING-AUDIT]`. I proceeded from the current manuscript, per your §1
   instruction to treat the repository as source of truth.
2. **Three of the four values in your §4 cannot be reproduced.** You describe the phase-1 pass as
   relying on best-singleton `0.8899/0.8101`, texture-homogeneity `0.8045/0.7003`, gap `0.0854`, and
   finite-family `0.9197/0.8416`. Only the first verifies. The texture-homogeneity baseline **was
   never run** (recorded `BLOCKED`), and the finite-family oracle is **0.9319/0.8609**, not
   0.9197/0.8416. Details and correct substitutes: `artifact/results/proposal_primary_claim_audit.md`.

Note also that there are **two worktrees** with different manuscripts. The latest is this one
(`/home/nada/PycharmProjects/ArchiTexture/paper`, 2026-08-11, frozen-feature-primary framing). The
sibling `/home/nada/PycharmProjects/ArchiTexture-gal-plan-closure/paper` is dated 2026-08-12 but holds
the **older** proposal-primary framing. Do not edit the sibling.

---

## 1. Executive verdicts

| Question | Verdict | Confidence |
| --- | --- | --- |
| Family-B evaluator definition | **RESOLVED.** It is the upstream TextureSAM `eval_no_agg_masks.py`, imported verbatim. All four headline rows reproduced exactly on first rerun. | **High** — independently re-executed |
| Valid matched-253 end-to-end table | **RESOLVED.** 10 automatic rows on an identical evaluator, GT, and 253-image population; 18/18 cross-checks against retained summaries PASS. | **High** — independently re-executed |
| `fpn_2` chronology | **VERIFIED YES** it was locked ~4.7 months before the WACV ablation. **VERIFIED NO** that it was chosen independently of RWTD. | **High** — dated manifests + git |
| Independent development protocol | **Some choices are independent, but a complete independent development protocol is not auditable.** | **High** for the negative; the gap is documented, not inferred |
| Three-level reproducibility | Analysis **EXACT** (18/18) · Deployed inference **EXACT** (after fixing an unrunnable config) · Historical retraining **PARTIAL** | **High** — all executed |

---

## 2. Paper-safe factual statements

Every statement is directly supported by the cited artifact.

**S01.** The Family-B evaluator is the released TextureSAM script
`ArchiTexture_NeurIPS_ED_submission_20260502/TextureSAM_upstream_20260303/eval_no_agg_masks.py`,
function `calculate_metrics_per_gt`. Calling it "the official TextureSAM evaluator" is **historically
justified** — it is the upstream authors' own released code, imported unmodified.

**S02.** Under that evaluator on the matched 253 RWTD images, the recovered ArchiTexture pipeline
scores **0.464469 mIoU / 0.701306 ARI** and the public TextureSAM checkpoint rerun scores
**0.468417 / 0.616292**. *(recomputed this audit; matches
`artifacts/paper_repro/source_data/main_results/rwtd_{architexture,texturesam}_common253_official.json`)*

**S03.** Under the same evaluator, default SAM2.1-small automatic mask generation scores
**0.162970 / 0.220629** on the matched 253 and **0.161459 / 0.218320** on all 256.
*(recomputed this audit; matches `.../rwtd_sam2_original_official.json` and
`rebuttal/ANSWERS_fixed253_reruns.md` Q022)*

**S04.** The 253-image population is all 256 RWTD images minus **{38, 362, 443}**, the three images for
which the public TextureSAM checkpoint emitted no masks. Every Family-B row scores exactly **506** GT
instances (253 x 2). *(measured this audit)*

**S05.** The Family-A fixed-253 feature-diagnostic population is **bit-identical** to the Family-B
common-253 population. *(set comparison of
`outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv` against the TextureSAM
export IDs)* This is a genuinely useful sentence: the two evaluator families differ **only** in scoring
rule, never in which images are scored.

**S06.** Under Family A on the matched 253, a ground-truth-selected best single proposal from the
frozen bank reaches **0.889871 / 0.810135**, while the automatic pipeline on the identical bank reaches
**0.768235 / 0.684167** — a **0.1216 mIoU** selection-and-grouping shortfall (0.889871 - 0.768235 = 0.121636; quoting it as 0.122 avoids the rounding mismatch against the printed 4-dp values).
*(`results/proposal_availability/per_image_availability.csv`, recomputed this audit)*

**S07.** The full-256 Family-A equivalents are **0.887980 / 0.808329** (oracle) and
**0.764184 / 0.680376** (automatic), a **0.1238 mIoU** shortfall; these reproduce
`paper/tables/oracle_recoverability.tex` and `paper/tables/proposal_results.tex` exactly. *(same source)*

**S08.** The best finite-family GT-selected candidate reaches **0.931946 / 0.860926** on matched-253
and **0.931710 / 0.859667** on full-256, over a family averaging **51.945** candidates per image.
*(`results/proposal_availability/`; `candidate_family_summary.csv`)*

**S09.** For SAM2.1-small, `fpn_2` is a **256-channel 64x64** map at stride 16 and is **bit-exactly**
the predictor's `image_embed` tensor. The canonical route performs **no spatial resampling** of it: the
shared 64x64 alignment is bit-exactly the identity, verified as `max|A2 - B2| = 0.0` over all 253
images. *(`artifact/results/fpn_ablation/`, `fpn_inventory.json`)*

**S10.** `fpn_2` was the locked primary representation from at least **2026-03-25**, roughly 4.7 months
before the WACV level ablation (commit `cd24e655`, 2026-08-14).
*(`research-site/site/experiments/sam3-stage2-coarse-vs-fine-probe/manifest.yaml`; git)*

**S11.** That 2026-03-25 study **selected the level by comparing all three on RWTD**
(`dataset_id: aviadcohz/RWTD`, 227 test images, a probe trained on an RWTD train split). RWTD therefore
informed the feature-level choice. *(same experiment's `repro/*/config.json`)*

**S12.** No RWTD image or label enters any training objective. Every retained training count is a
synthetic PTD scene or PTD texture image count: encoder **30,000/6,000** images; Stage-A **480** scenes;
v3/v4/v6/v8 **900 / 270 / 1800 / 160** scenes; rescue **256** scenes.
*(bundle `*_metrics.json`, encoder checkpoint metadata)*

**S13.** No RWTD ground truth is available at inference. The deployed entry point loads pre-trained
bundles by path and never opens a label file. *(`reproduce_deployed_rwtd.py`, `configs/deployed_rwtd.yaml`)*

**S14.** A contemporaneous lock manifest dated **2026-03-05** declares `rwtd_label_training: false`
and `rwtd_label_hparam_search: false` with SHA-256 pins on six training/eval scripts. It covers the
**proposal route only** and predates the feature-level study by 20 days.
*(`.../configs/no_leakage_lock_manifest.json`)*

**S15.** Analysis reproduction is exact: `python reproduce_main.py --config configs/wacv_main.yaml`
exits 0 with **18/18 checks passed**, regenerating Tables 1-3, bootstrap intervals, and failure audits
from frozen per-image artifacts. *(executed this audit)*

**S16.** Deployed-inference reproduction is exact: all seven checksum gates MATCH (6 file hashes plus the proposal-bank content digest) and the pipeline
regenerates the retained predictions **byte-for-byte on all 256 images**. *(executed this audit; see
`artifact/audits/reproducibility_three_levels.json`)*

**S17.** The frozen proposal bank contains exactly **9,740** masks over 256 images — mean **38.05**,
min **29**, max **51** per image — content digest
`bbee5007889dd274855a63be33c52a561cbae9152e4e766750458acd0530224c`. *(direct enumeration this audit)*

**S18.** The deployed repair stage is a **balanced logistic-regression** safe-switch classifier
(`logreg_balanced`, val AUC 0.8884) plus a **HistGradientBoostingRegressor** gain regressor
(val MAE 0.2273), trained on **256** generated scenes / 2,223 train pairs / 564 val pairs.
*(`bundles/rescue/..._metrics.json`)*

**S19.** The paper's "256 rescue samples" **is corroborated** by
`synthetic_samples_generated: 256` in the retained rescue metrics. This closes the publish-blocker
recorded in `rebuttal/TRAINING_COUNT_PROVENANCE.md` reconciliation item 2, which was written when the
rescue bundle was still off-disk.

**S20.** Historical retraining is partial: training code, hyperparameters, scene counts, dependency
lockfiles, and learner versions are retained; scene manifests, source-pair manifests, split membership,
sample ordering, and all seeds are **missing**. *(handoff inventory this audit)*

**S21.** The manuscript's static integrity is clean: **0** unresolved references, **0** undefined
citations (16 cite keys, all present in `refs.bib`), **0** duplicate labels, **0** missing graphics or
`\input` targets, **0** literal `??`, across the 27 reachable `.tex` files. *(static scan this audit)*

**S22.** The last real build (`paper/main.log`, 2026-08-11 17:07, matching `main.pdf`) recorded
**14 pages, 0 overfull boxes**, and no undefined-reference or undefined-citation warning.

---

## 3. Claims the paper must NOT make

**N01.** Do **not** cite a texture-homogeneity fixed-rule result (`0.8045 / 0.7003`). It was never
run — `results/proposal_baselines/summary.csv` records `F3_texture_homogeneity ... BLOCKED`.

**N02.** Do **not** cite `0.9197 / 0.8416` as the finite-family oracle. The artifact says
0.9319/0.8609 (matched-253) or 0.9317/0.8597 (full-256).

**N03.** Do **not** cite a `0.0854` mIoU gap. The supported gaps are **0.1216** (matched-253) and
**0.1238** (full-256).

**N04.** Do **not** make any cross-family numerical comparison. 0.7642 (Family A) and 0.4611
(Family B) are the *same masks*; their difference is a scoring convention, not a result.

**N05.** Do **not** claim ArchiTexture beats TextureSAM on mIoU. It does not: 0.4645 vs 0.4684. The
supported claim is the ARI gap (0.7013 vs 0.6163).

**N06.** Do **not** claim an independent development protocol, a held-out RWTD split, or a-priori
feature-level selection. RWTD was used to choose the pyramid level on 2026-03-25.

**N07.** Do **not** claim exact historical retraining. Seeds, scene manifests, and split membership are
not retained.

**N08.** Do **not** write "21/21 PASS". This repository produces **18/18**.

**N09.** Do **not** publish `2200`, `520`, or `960` as training-scene counts. They are code defaults
contradicted by the retained metrics (900, 160, 256 respectively).

**N10.** Do **not** present best-singleton or best-finite-family as methods or baselines. Both select
using ground truth and are ceilings.

**N11.** Do **not** mix full-256 and common-253 rows in one comparison without labelling both.

**N12.** Do **not** describe the fixed-rule baselines as weak on mIoU under Family B — medoid (0.4673)
and affinity-CC (0.4664) both exceed the full method's 0.4645. The separation is in ARI.

**N13.** Do **not** call `fpn_2`'s coarseness the *cause* of its advantage. Coarsening is what the
finer levels *gain* from, and they still lose by 0.21-0.32 mIoU.

**N14.** Do **not** cite `0.4700 / 0.6200`. No such aggregate exists anywhere in the repository.

---

## 4. Final Family-B table

Matched-253, identical evaluator, identical GT, 506 scored GT instances per row. Automatic methods
only; GT-aided oracles excluded.

| Method | n | mIoU | ARI | GT at inference | Supervision |
| --- | ---: | ---: | ---: | --- | --- |
| Default SAM2.1-small (AMG) | 253 | 0.162970 | 0.220629 | no | none |
| TextureSAM public checkpoint rerun | 253 | **0.468417** | 0.616292 | no | external |
| Medoid single proposal (fixed rule) | 253 | 0.467321 | 0.508701 | no | none |
| Affinity-threshold CC (fixed rule) | 253 | 0.466426 | 0.308908 | no | none |
| **ArchiTexture final (grouping + safe repair)** | 253 | 0.464469 | **0.701306** | no | PTD-only |
| ArchiTexture core only (no repair) | 253 | 0.455792 | 0.681208 | no | PTD-only |
| Learned one-proposal selector | 253 | 0.451174 | 0.560087 | no | PTD-only |
| Greedy similarity merge (fixed rule) | 253 | 0.444192 | 0.519692 | no | none |
| Agglomerative bipartition (fixed rule) | 253 | 0.435374 | 0.589805 | no | none |
| Spectral bipartition (fixed rule) | 253 | 0.433927 | 0.594759 | no | none |

Excluded GT-aided ceilings: bank upper bound **0.518338 / 0.857974**; single-proposal oracle
**0.514210 / 0.814619**.

Full provenance, commands, and directory hashes:
`artifact/results/family_b_matched253_end_to_end.{csv,md}`.

---

## 5. Evaluator definitions

### Family A — per-image partition-invariant evaluator (`architexture_binary_v1`)

Implemented in `scripts/feature_clustering/src/rwtd_sam3/eval/metrics.py`
(`compute_partition_metrics`, `encode_partition_labels`, `compute_binary_metrics`,
`compute_adjusted_rand_index`).

For each image the prediction is reduced to a **binary partition** `(P_A, P_B)` and the ground truth to
`(Y_A, Y_B)`. Then

- mIoU = mean of IoU(P_A, Y_A) and IoU(P_B, Y_B), where an empty-empty pair scores IoU 1.0;
- ARI = adjusted Rand index over per-pixel 4-state labels {0 background, 1 A-only, 2 B-only, 3 overlap};
- because RWTD is label-symmetric, **both** cluster-to-region assignments are scored and the better is
  kept, ranked by mIoU then ARI;
- the dataset score is the **unweighted mean over images**.

Paper-ready: *"a per-image, permutation-invariant partition evaluator: each image contributes the mean
IoU of its two region masks and an ARI over the four-state per-pixel partition encoding, maximised over
the two label assignments, then averaged over images."*

### Family B — upstream TextureSAM no-aggregation region evaluator

`eval_no_agg_masks.py`, released by the TextureSAM authors and imported unmodified.

- **GT construction:** each unique grey value in the GT PNG becomes one binary GT instance. For RWTD
  that is exactly 2 instances per image.
- **Predictions:** every `mask_*_<imageID>.png` in the prediction folder, thresholded at `== 255`. Note
  the regex captures **group 2** as the image key, so the on-disk convention is
  `mask_{maskIndex}_{imageID}.png` — the upstream variable naming is misleading but the exports match
  the code's actual behaviour.
- **No aggregation:** predicted masks are *never* merged into a partition. Each raw mask is scored
  separately. This is what "no-aggregation" means.
- **No matching:** for each GT region, *every* predicted mask with **non-zero** overlap is scored
  against it. There is no greedy, optimal, or one-to-one assignment, and one predicted mask may be
  scored against both GT regions.
- **Per-pair metrics:** IoU of the two binary masks; ARI = `sklearn.adjusted_rand_score` on the two
  flattened binary masks — i.e. pixelwise ARI between two 2-partitions, not over a reconstructed
  multi-region map.
- **Aggregation hierarchy:** per (image, GT region), average over its overlapping predicted masks →
  sum over all such regions across all images → divide by the **number of GT regions that received at
  least one overlapping mask**. It is a flat average over GT instances, **not** per-image then averaged.
- **Missing predictions:** an image absent from the prediction folder is **skipped entirely** (its GT
  regions never enter numerator or denominator). This is exactly why the TextureSAM population is 253.
- **Empty overlap:** a GT region with no overlapping mask records 0.0 in the per-region dict but is
  **excluded** from the aggregate denominator.
- **No complements are generated. No thresholds beyond `== 255`. No resizing. No valid-pixel masking.
  No randomness** — the computation is fully deterministic.

Paper-ready: *"the evaluator released with TextureSAM, which scores every raw predicted mask that
overlaps a ground-truth region against that region and averages over ground-truth regions without
aggregating masks into a partition."*

**Naming.** "Official RWTD evaluator" and "no-aggregation evaluator" are both **defensible**: the code
is the upstream authors' released `eval_no_agg_masks.py`, and "no aggregation" is its own distinguishing
property against the sibling `eval_agg_masks.py`. If you prefer a neutral scientific name, use
**"the upstream region-level no-aggregation evaluator"** and cite the TextureSAM repository.

**Why the two families are not interchangeable.** Family A rewards committing to one clean partition.
Family B rewards emitting masks that each overlap a region well, and penalises emitting many poor ones.
A method emitting one good mask per image (ArchiTexture, 1.0 masks/image) and one emitting many
(default SAM, 38.09 masks/image) are treated completely differently. Same masks, different question.

---

## 6. `fpn_2` provenance

**Verdict: VERIFIED YES it predates the WACV ablation; VERIFIED NO that it is independent of RWTD.**

Safe sentence:

> We use the coarsest frozen SAM2.1-small pyramid level, a 256-channel 64x64 map at stride 16, which is
> bit-exactly the `image_embed` tensor the SAM-2 mask decoder consumes and therefore requires no spatial
> resampling. This level was fixed early in the project on the basis of exploratory RWTD comparisons;
> the ablation reported here was run afterwards, on the final protocol, and confirms that no finer level
> and no simple multiscale fusion improves on it.

Full timeline, commits, config excerpts, and the unsafe sentence: `artifact/audits/fpn2_provenance_audit.md`.

---

## 7. RWTD data-use / development protocol

**Verdict: Some choices are independent, but a complete independent development protocol is not
auditable.**

Safe sentence:

> RWTD is used for evaluation only: no RWTD image or label enters any training objective, and no RWTD
> ground truth is available at inference. Supervision for every learned component comes from
> procedurally generated texture scenes, and all validation splits are synthetic. We do not claim an
> independently archived development protocol on RWTD: the frozen pyramid level was fixed after
> exploratory comparisons on RWTD, and the derivation of several fixed thresholds is not recoverable
> from the retained artifacts.

Full component-by-component table: `artifact/audits/rwtd_data_use_and_development_protocol.md`.

---

## 8. Reproducibility

```
analysis reproduction:            EXACT
deployed inference reproduction:  EXACT
historical retraining:            PARTIAL
```

Paragraph: see §"Paper-ready wording" in `artifact/audits/reproducibility_three_levels.md`.

**Two packaging defects you should know about** (both found and worked around in this audit; neither
affects any reported number):

1. `configs/deployed_rwtd.yaml` was **not parseable YAML** — unquoted `${...}` inside flow mappings
   plus two missing spaces after colons. The advertised one-command deployed reproduction has never
   run from a clean checkout. Fixed in this commit.
2. `reproduce_deployed_rwtd.py --repath` rewrites four bundle pickles **in place**, permanently
   breaking their hash gate. After one run the script exits 2 before doing anything. Restore from
   `GAL_DEPLOYED_BINARY_HANDOFF.zip` to reset. Not fixed — it needs a design decision.

---

## 9. Learned-pipeline provenance (compact)

| Component | Type | Retained count | Supervision |
| --- | --- | --- | --- |
| Proposal bank | frozen, read-only | 9,740 masks / 256 images; 38.05 mean, 29 min, 51 max | n/a |
| Texture encoder | `timm` Swin-B `swin_base_patch4_window7_224`, 512-D, 56 classes, 224 px | 30,000 train / 6,000 val | PTD texture labels |
| Proposal descriptor | 1084-D = 60 handcrafted + 512-D Swin-B region + 512-D ring | n/a | n/a |
| Stage-A pair+component | RandomForest, threshold 0.44 | 480 scenes | PTD synthetic |
| Merge / graph `v3` | HistGB classifier + regressor | 900 scenes | PTD synthetic |
| Set scorer `v4` | HistGB classifier, 16-D | 270 scenes | PTD synthetic |
| Coverage scorer `v6` | HistGB classifier + regressor, 20-D | 1,800 scenes | PTD synthetic |
| Core/partition `v8` | HistGB classifier + regressor, 26-D | 160 scenes | PTD synthetic |
| Safe-switch classifier | **balanced logistic regression** | 256 scenes / 2,223 train pairs | PTD synthetic |
| Gain regressor | **HistGradientBoostingRegressor** | same | PTD synthetic |
| RWTD labels in training | **none** | | |

Corrections, hashes, and the closed 256-vs-960 blocker: `artifact/audits/learned_pipeline_provenance.md`.

---

## 10. Natural-image scope

**Answer: VERIFIED YES, with one qualifier the paper must state.**

RWTD is the only non-generated natural-image dataset carrying **quantitative evaluation of the primary
claim**. `paper/tables/feature_parity.tex` — the frozen-feature clustering table that is the paper's
headline — has `n = 253` RWTD images in every row and no other dataset.

The qualifier: **CAID is a second natural quantitative dataset in the manuscript**, but only for the
*secondary proposal route* and only in the appendix. `paper/tables/caid_secondary.tex` reports a full
method-vs-TextureSAM comparison on 3,104 images under a partition-invariant evaluator. It is not
qualitative and it is not generated, so a sentence like "RWTD is our only quantitative natural-image
evaluation" would be **false as written**. Its prediction artifacts are also off-disk
(`rebuttal/DATASET_VARIANT_MATRIX.md`), so it is reported-only and not re-verifiable here — a further
reason not to lean on it.

The other routes are correctly scoped already: STLD is synthetic; the ControlNet bridge is generated;
DeTexture/ADE20K is legacy and cut (`paper/sections/03` states quantitative ADE20K is out of scope).

Precise paragraph for the paper:

> Our primary claim rests on a single natural-image benchmark. RWTD is the only non-generated
> natural-image dataset on which the frozen-feature diagnostic is evaluated quantitatively; STLD and
> the ControlNet bridge are synthetic, and the CAID breadth check in the appendix covers only the
> secondary proposal route. We therefore scope the primary finding to RWTD and do not claim that it
> generalises across natural texture domains.

---

## 10b. Compile / broken-reference audit

```
compile:                 NOT RUN (no TeX distribution on this machine)
unresolved references:   0
undefined citations:     0
missing assets:          0
duplicate labels:        0
literal "??" in source:  0
```

A live clean compile was **not possible**: `pdflatex`, `xelatex`, `lualatex`, `latexmk`, and
`tectonic` are all absent, and no TeX Live installation exists. I did not want to report a PASS I had
not observed, so I substituted two checks:

1. **Static scan** across the 27 `.tex` files reachable from `main.tex` — resolved every `\ref`,
   `\Cref`, `\cref`, `\autoref`, `\eqref` against the 40 defined labels; every one of the 16 cite keys
   against the 43 keys in `refs.bib`; every `\includegraphics` and `\input` target against the
   filesystem. All clean, and no label is defined twice.
2. **Retained build log.** `paper/main.log` (2026-08-11 17:07, mtime-consistent with `main.pdf`)
   records `Output written on main.xdv (14 pages)`, **0 Overfull boxes**, and no undefined-reference
   or undefined-citation warning. The last real build passed.

**Action for the writer:** re-run a real compile wherever the paper is actually built. The static
evidence says nothing is broken, but it cannot catch float placement, page overflow, or `natbib`
runtime issues.

Note that `paper/main.bbl` is dated 2026-04-30 while `main.log` is 2026-08-11, so the build used a
stale `.bbl`. Re-run `bibtex` as part of the next compile.

---

## 11. Remaining unknowns

**U01.** The provenance of `0.8045 / 0.7003` and `0.9197 / 0.8416`. They are not in this repository and
I could not determine what computation produced them. **UNRESOLVED — needs the phase-1 author.**

**U02.** Whether the 2026-03-25 RWTD probe's train split overlaps fixed-253. The split membership is not
retained. Any train/test separation from that era is **not auditable**. Resolving it would require
re-deriving a historical split — a new experiment, so out of scope per your §13.

**U03.** The derivation of the fixed thresholds (0.44, 0.30, 0.35, 0.41, 0.85, `oracle_slack` 0.01).
Recorded in the bundles, but *how they were chosen* is unrecorded. Cannot confirm or exclude RWTD-informed
tuning. **UNRESOLVED — absence of evidence.**

**U04.** The route-ordering design history (merge → core → rescue). Not archived. **UNRESOLVED.**

**U05.** Live LaTeX compilation. **No TeX distribution is installed on this machine** — no `pdflatex`,
`xelatex`, `lualatex`, `latexmk`, or `tectonic`. I substituted a full static audit (§2 S21) and read the
retained `main.log` from the last real build (§2 S22). A live compile must be re-run wherever the paper is
actually built.

**U06.** CAID's underlying prediction artifacts are off-disk, so its appendix numbers are reported-only
and could not be re-verified here.

---

## 12. Exact files the writing agent should modify

Under `/home/nada/PycharmProjects/ArchiTexture/paper/` (**not** the sibling worktree):

| Purpose | File | Why |
| --- | --- | --- |
| Abstract | `abstract.tex` | Currently mixes Family-A (0.7642/0.6804) and coverage (245/256) without naming the evaluator on first use |
| Intro | `sections/01_intro.tex` | Carries the 0.8901/0.8100 headline and the two-level framing |
| Problem / evaluator hygiene | `sections/03_problem_formulation.tex` | Holds the Family-A/B paragraph — replace with the §5 definitions above; the word "official" is defensible, keep it but cite the upstream repo |
| Feature section | `sections/04_feature_space_recovery.tex` | Add the S09 `fpn_2` shape/`image_embed` sentence and the S10/S11 provenance caveat |
| Proposal availability | `sections/05_proposal_space_recovery.tex` | Add the S06/S07 availability-vs-automatic gap; do **not** add N01-N03 |
| Automatic methods | `sections/06_datasets_and_protocol.tex` | Learned-pipeline paragraph — reconcile against §9 |
| Results | `sections/07_results.tex` | Where the Family-B comparison lives; add the S03 default-SAM row |
| Limitations | `sections/08_discussion_limitations.tex` | Add S11 (RWTD informed the level choice), S20, and §10 natural-image scope |
| Reproducibility note | `sections/09_broader_impact_or_repro.tex` | Update to the three-level EXACT/EXACT/PARTIAL framing |
| Appendix | `appendix.tex` | Already handles the archived scale diagnostics honestly; needs the "18/18" correction |
| Tables | `tables/feature_parity.tex`, `oracle_recoverability.tex`, `proposal_results.tex`, `proposal_swap.tex` | Live main-result tables |

**Orphaned files** — present and edited in git but **not reachable from `main.tex`**. Do not spend
effort on them, and do not assume changes there appear in the PDF:
`tables/proposal_ablation.tex`, `tables/route_protocol.tex`, `figures/fig_recoverability_loci.tex`.

**Generated tables I produced** (safe to `\input` or transcribe):
`artifact/results/family_b_matched253_end_to_end.csv`.
