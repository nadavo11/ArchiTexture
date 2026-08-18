> **ARCHIVED — NOT FOR CURRENT PAPER RESULTS.** Superseded evaluator convention; retained for audit only. Current results: `artifact/results/official_rwtd_unified/`.

# Family-B matched-253 end-to-end comparison

Every row below was **re-scored from retained predictions in this audit** by importing the
upstream TextureSAM evaluator module verbatim. No row is copied from a retained summary; the
retained summaries are used only as PASS/FAIL targets (see `verification` below).

- **Evaluator:** `ArchiTexture_NeurIPS_ED_submission_20260502/TextureSAM_upstream_20260303/eval_no_agg_masks.py`,
  function `calculate_metrics_per_gt` (plus `load_gt_masks_as_instances` and `load_masks_from_folder`).
- **Ground truth:** `.../TextureSAM_upstream_20260303/Kaust256/labeles/*.png`, 256 files.
- **Population:** the 253 RWTD image IDs for which the public TextureSAM rerun emitted at least one
  mask, i.e. all 256 minus **{38, 362, 443}**. Every row is restricted to exactly this set.
- **GT instances scored:** 506 for every row (253 images x 2 GT regions), so no row silently drops
  a region.

## Table

| Method | n | mIoU | ARI | GT at inference | Supervision |
| --- | ---: | ---: | ---: | --- | --- |
| Default SAM2.1-small (AMG) | 253 | 0.162970 | 0.220629 | no | none |
| TextureSAM public checkpoint rerun | 253 | **0.468417** | 0.616292 | no | external TextureSAM training |
| Medoid single proposal (fixed rule) | 253 | 0.467321 | 0.508701 | no | none |
| Affinity-threshold CC (fixed rule) | 253 | 0.466426 | 0.308908 | no | none |
| **ArchiTexture final (grouping + safe repair)** | 253 | 0.464469 | **0.701306** | no | PTD-only synthetic |
| ArchiTexture core only (no repair) | 253 | 0.455792 | 0.681208 | no | PTD-only synthetic |
| Learned one-proposal selector | 253 | 0.451174 | 0.560087 | no | PTD-only synthetic |
| Greedy similarity merge (fixed rule) | 253 | 0.444192 | 0.519692 | no | none |
| Agglomerative bipartition (fixed rule) | 253 | 0.435374 | 0.589805 | no | none |
| Spectral bipartition (fixed rule) | 253 | 0.433927 | 0.594759 | no | none |

Machine-readable form with artifact paths, directory SHA-256, and commands:
`artifact/results/family_b_matched253_end_to_end.csv`.

## One-sentence interpretation per row

- **Default SAM2.1-small** — an untuned automatic mask generator emitting ~38 masks per image scores
  near the floor of this evaluator, because most raw masks overlap a GT region with tiny IoU and every
  such mask is averaged in.
- **TextureSAM public checkpoint** — the strongest mIoU in the table, and the reference comparator; it
  emits ~3.9 masks per image.
- **Medoid single proposal** — a no-learning centrality rule over the frozen bank is within 0.0011 mIoU
  of TextureSAM, which shows mIoU alone barely separates methods under this evaluator.
- **Affinity-threshold CC** — high mIoU with the lowest ARI in the table; it finds overlapping regions
  but not a coherent partition.
- **ArchiTexture final** — the highest ARI in the table by a clear margin, with mIoU 0.0039 below
  TextureSAM.
- **ArchiTexture core only** — the same pipeline without safe repair; repair adds +0.0087 mIoU and
  +0.0201 ARI here.
- **Learned one-proposal selector** — restricting the method to a single proposal costs 0.141 ARI,
  which is the quantitative cost of not grouping.
- **Greedy similarity merge / agglomerative / spectral** — no-learning grouping baselines; all three
  land below both the learned method and TextureSAM on both metrics.

## Exact safe comparison statements

1. On the same 253 RWTD images and under the identical upstream `eval_no_agg_masks.py` evaluator,
   ArchiTexture reaches 0.7013 ARI against 0.6163 for the public TextureSAM rerun, while its mIoU is
   0.4645 against 0.4684.
2. Every row in the table above is directly comparable to every other row: identical evaluator,
   identical GT, identical 253-image population, identical 506 scored GT instances.
3. Safe repair improves the ArchiTexture core on both metrics under this evaluator
   (0.4558 -> 0.4645 mIoU, 0.6812 -> 0.7013 ARI).
4. Removing grouping (the learned one-proposal selector) costs 0.1412 ARI relative to the full method.
5. No no-learning fixed-rule baseline exceeds the full method on ARI; the best of them
   (spectral, 0.5948) is 0.1065 below it.

## Forbidden comparisons

- **Do not** compare any number in this table with a Family-A number (0.7642 / 0.6804 / 0.8901 /
  0.8880 / 0.9317). They score the same masks under a different rule and are not on a common scale.
- **Do not** compare a common-253 row here with a full-256 number. Full-256 values are recorded in
  the CSV `notes` column for each ArchiTexture row; the default-SAM full-256 value is
  0.161459 / 0.218320 and its common-253 value is 0.162970 / 0.220629.
- **Do not** claim ArchiTexture beats TextureSAM on mIoU. It does not (0.4645 < 0.4684).
- **Do not** describe the fixed-rule baselines as weak on mIoU. Two of them (medoid 0.4673, affinity
  0.4664) are numerically above the full method's mIoU. The separation is in ARI.
- **Do not** add the GT-aided oracle rows to this table (see below).

## Deliberately excluded rows

| Row | Value | Why excluded |
| --- | --- | --- |
| Bank upper-bound oracle | 0.518338 / 0.857974 | GT-aided ceiling, not an automatic method |
| Single-proposal oracle | 0.514210 / 0.814619 | GT-aided ceiling, not an automatic method |
| `hybrid_stagea_eval/official_common253` | 0.455792 / 0.681208 | Predictions are **byte-identical** to core-only; it is the same row under another name |
| `reviewer_oracles_rwtd_full256/final_release` | 0.464469 / 0.701306 | Predictions are **byte-identical** to the ArchiTexture final export; same row under another name |
| Texture-homogeneity fixed rule (F3) | -- | Never run. `results/proposal_baselines/summary.csv` records it as `BLOCKED`; no artifact exists |
| F1 largest-valid / F2 most-balanced / F5 linear / F6 MLP selectors | -- | Recorded `BLOCKED`; no artifacts exist |

## Verification against retained summaries

| Row | Retained artifact | Retained value | Recomputed value | Status |
| --- | --- | --- | --- | --- |
| Default SAM2.1-small full-256 | `artifacts/paper_repro/source_data/main_results/rwtd_sam2_original_official.json` | 0.16145866726502756 / 0.21831960989768526 | 0.161459 / 0.218320 | **PASS** |
| Default SAM2.1-small common-253 | `rebuttal/ANSWERS_fixed253_reruns.md` (Q022) | 0.16297 / 0.22063 | 0.162970 / 0.220629 | **PASS** |
| TextureSAM common-253 | `artifacts/paper_repro/source_data/main_results/rwtd_texturesam_common253_official.json` | 0.4684171525279216 / 0.616292078259886 | 0.468417 / 0.616292 | **PASS** |
| ArchiTexture common-253 | `artifacts/paper_repro/source_data/main_results/rwtd_architexture_common253_official.json` | 0.46446892972081827 / 0.7013057021572455 | 0.464469 / 0.701306 | **PASS** |
| ArchiTexture full-256 | `.../release_swinb_full256_audit/official_eval_full256.json` | 0.46110414433944885 / 0.6965752621397988 | 0.461104 / 0.696575 | **PASS** |
| Core only common-253 | `rebuttal/DATASET_VARIANT_MATRIX.csv` | 0.4558 / 0.6812 | 0.455792 / 0.681208 | **PASS** |
| Learned selector common-253 | `rebuttal/DATASET_VARIANT_MATRIX.csv` | 0.4512 / 0.5601 | 0.451174 / 0.560087 | **PASS** |
| Bank upper bound common-253 | `rebuttal/DATASET_VARIANT_MATRIX.csv` | 0.5183 / 0.8580 | 0.518338 / 0.857974 | **PASS** |
| 5 fixed-rule baselines common-253 | `results/proposal_baselines/summary.csv` | 0.4673 / 0.4664 / 0.4339 / 0.4354 / 0.4442 (mIoU) | identical to 4 dp | **PASS** |

**18 of 18 checked values reproduce.** No FAIL.
