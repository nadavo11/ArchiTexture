# GAL BINARY HANDOFF — SCIENTIFIC DISCREPANCY CHECK

Checked whether the recovered executable binaries reveal that the **manuscript** materially
misdescribes training data, use of RWTD labels, proposal source, method structure, evaluator,
supervision, thresholds, or model family.

## Result: **NO MATERIAL SCIENTIFIC DISCREPANCY FOUND** (vs the manuscript)

Point-by-point, the deployed binaries **confirm** paper §05:
| claim in paper §05 | recovered binary evidence | verdict |
|---|---|---|
| frozen proposal generator; only commitment layer learned | bank is fixed input; learners act above it | ✅ confirms |
| Stage-A pair-merge + component-score core | v3 pair_model + score_model (10-D) | ✅ |
| 1084-D hybrid descriptor (60 handcrafted + 1024 encoder) | encoder 512+512 + 60 handcrafted | ✅ |
| RWTD-only learned dense-rescue switch (`candidate_cls`) | rescue bundle `decision_architecture=candidate_cls`, logreg + HGBR | ✅ |
| trained on 480 (Stage-A) / 256 (acute repair_mix) PTD-only samples | metrics JSONs: 480 / 256, `train_core_mode=repair_mix` | ✅ |
| `oracle_safe_winner` labels; supervision = gt over synthetic | rescue `label_mode=oracle_safe_winner`, `supervision_source=gt` | ✅ |
| tree-based small decision layer | HGB classifiers/regressors + balanced logreg | ✅ |
| thresholds (pair 0.44 etc.) | bundles carry pair 0.44 / v4 0.30 / v6 0.35 / v8 0.41 | ✅ |
| RWTD labels not used to train | supervision is oracle over **synthetic PTD** scenes; RWTD used only for eval | ✅ |

## The only correction is to OUR earlier interim conclusion (already flagged)
`GAL_RECOVERY_SCIENTIFIC_DISCREPANCIES.md` D-1 stands and is now **doubly confirmed**: the prior SF-10
"learned method not reproducible" was a false negative from reproducing a *different, reconstructed*
pipeline. The deployed pipeline reproduces byte-identically from the exact binaries (smoke 10/10; see
reproduction report). This is a correction to our own closure documents, **not** to the paper. SF-10's
"not reproducible" implication must not enter the manuscript.

## Note on the `v9` alias (labeling hazard, not a discrepancy)
The release summary labels the Stage-A core mask root as `v9_masks_root`. It is byte-identical to the
Stage-A Swin-B core, **not** the strict-v9 gate output. Manuscript/appendix wording must not imply the
strict `v4/v6/v7/v8/v9` gate chain is the deployed core (it is the v9stack core-surrogate feeding the
rescue layer; the final "v9 masks" are the Stage-A core). This is a naming clarification for the writer.
