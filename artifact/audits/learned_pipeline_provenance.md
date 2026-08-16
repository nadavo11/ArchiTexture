# Learned proposal-route provenance (canonical, current truth)

Everything below was read **directly out of the recovered deployed artifacts in this audit** —
the bundle pickles, their sibling `*_metrics.json`, and the encoder checkpoint metadata — not copied
from prose. Where an earlier document disagrees, this table wins and the disagreement is named.

Handoff root: `external/gal_binary_handoff_working/gal_deployed_binary_handoff/`

## Canonical table

| Component | Type / architecture | Retained training count | Supervision | Artifact + hash |
| --- | --- | --- | --- | --- |
| **Proposal generator** | Frozen SAM-derived prompt bank, exported once, consumed read-only | n/a | n/a | `proposal_bank/payload`, content digest `bbee5007889dd274855a63be33c52a561cbae9152e4e766750458acd0530224c` |
| **Proposal bank size** | **9,740 masks over 256 images**; mean **38.05**/image, **min 29**, **max 51** | n/a | n/a | measured by direct file enumeration in this audit |
| **Texture encoder** | `timm:swin_base_patch4_window7_224`, ImageNet-pretrained, 56 texture classes, 224 px input, **512-D** embedding, SupCon aux (weight 0.12, temp 0.07), best val acc 0.2377 | **30,000 train / 6,000 val** PTD texture images | PTD synthetic texture class labels | `encoder/ptd_encoder_swinb_pre_ring.pt`, sha256 `b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c` |
| **Proposal descriptor** | **1084-D** = 60 handcrafted texture statistics + 512-D Swin-B region embedding + 512-D ring context | n/a | n/a | `paper/sections/06_datasets_and_protocol.tex`; encoder emb_dim 512 confirms the two 512-D blocks |
| **Stage-A pair + component learner (deployed)** | RandomForest pair classifier + component scorer, `pair_threshold` 0.44 | **480 synthetic scenes** (9,144 pair / 6,390 component train examples; pair val AUC 0.9940, F1 0.9768) | PTD-only synthetic | `artifacts/ptd_learned_swinb_pre_ring_metrics.json` |
| **Merge / graph learner (`ptd_v3`)** | `HistGradientBoostingClassifier` (pair) + `HistGradientBoostingRegressor` (score), threshold 0.44 | **900 synthetic scenes** (18,190 pair / 11,507 component train; pair val AUC 0.9965) | PTD-only synthetic | `bundles/v3/...pkl` sha256 `39a0421feaebf6d4...`, `ptd_v3_graph_metrics.json` |
| **Set scorer (`ptd_v4`)** | `HistGradientBoostingClassifier`, threshold 0.30, 16-D features | **270 synthetic scenes** (1,734 train / 898 val; val AUC 0.9992) | PTD-only synthetic | `bundles/v4/...pkl` sha256 `ae7b6cf59632d8c9...` |
| **Coverage scorer (`ptd_v6`)** | `HistGradientBoostingClassifier` + `HistGradientBoostingRegressor`, threshold 0.35, 20-D | **1,800 synthetic scenes** (13,792 cls / 16,994 reg train; val AUC 0.9974) | PTD-only synthetic | `bundles/v6/...pkl` sha256 `5eae5a3b34c22fce...` |
| **Core / partition selector (`ptd_v8`)** | `HistGradientBoostingClassifier` + `HistGradientBoostingRegressor`, threshold 0.41, 26-D | **160 synthetic scenes** (1,026 cls / 1,484 reg train; 40 val groups; val AUC 0.9884) | PTD-only synthetic | `bundles/v8/...pkl` sha256 `ae8bfebf47d3a7e7...` |
| **Repair / safe-switch classifier** | **balanced logistic regression** (`cls_model: logreg_balanced`), `repair_core_prob` 0.85, `oracle_slack` 0.01, label mode `oracle_safe_winner`, core surrogate `v9stack` | **256 synthetic scenes generated** (`synthetic_samples_generated: 256`, target 256); **2,223 train pairs / 564 val pairs / 51 val groups**; val AUC 0.8884 | PTD-only synthetic | `bundles/rescue/...pkl` sha256 `24855a18aac55271...` + its `_metrics.json` |
| **Gain regressor** | `HistGradientBoostingRegressor`, val MAE 0.2273 | same 256-scene rescue set | PTD-only synthetic | same rescue bundle (`reg_model`) |
| **Do RWTD labels enter training?** | **No.** Every count above is a PTD synthetic scene or PTD texture image count. No RWTD image or label appears in any training-side artifact. | | | |
| **Inference stack** | `external/gal_env/openworldsam_reproducer` (torch 2.5.1+cu121 / scikit-learn 1.7.2 / timm 0.6.13), `PYTHONNOUSERSITE=1`, entry point `code/run_texturesam2_acute_learned_rescue.py` | | | `configs/deployed_rwtd.yaml` |

## Corrections to the counts named in the audit request

| Claim in the request | Status | Correction |
| --- | --- | --- |
| "~2.2K merge scenes" | **WRONG as a scene count** | The deployed merge learner used **900** scenes. `~2200` is the `--synthetic-samples-v3` **code default** in `scripts/run_strict_ptd_v8_partition.py:63`, never the deployed value. Separately, `2223` is the rescue learner's **train-pair** count — a different unit for a different component. Both are easy to mistake for "2.2K scenes"; neither is one. |
| "~520 core/partition scenes" | **WRONG** | The deployed partition selector (`ptd_v8`) used **160** scenes. `520` is the `--synthetic-samples-v8` code default, and separately the `ptd_v8` classifier's `max_iter`. Two unrelated 520s. |
| "~960 rescue scenes" | **WRONG** | The code default is 960, but the retained rescue metrics record **256 generated (target 256)**. |
| "balanced logistic safe-switch classifier" | **CORRECT** | `cls_model: "logreg_balanced"`. Confirmed. |
| "HistGBT gain regressor" | **CORRECT** | `reg_model: HistGradientBoostingRegressor`. Confirmed. |

### Newly resolved: the 256-vs-960 rescue blocker

`rebuttal/TRAINING_COUNT_PROVENANCE.md` (row 3-4, reconciliation item 2) flags the paper's "256 rescue
samples" as **publish-blocking**, on the grounds that "the deployed rescue bundle is absent" and "the
actual count is not in any retained metrics file", and suspects the `s256` filename tag encodes an
image size rather than a sample count.

**That blocker is now closed.** The deployed rescue bundle *and* its metrics JSON are present in the
recovered handoff, and the metrics file states:

```json
"synthetic_samples_generated": 256,
"synthetic_samples_target": 256
```

So the paper's "256 rescue samples" **is corroborated by a retained metrics artifact**. The
`TRAINING_COUNT_PROVENANCE.md` verdict on this row is stale and should be updated. (The observation
that `s256` in the filename separately denotes `--synthetic-image-size 256` remains true; the two
coincide numerically by accident.)

## Two distinct learner lines — do not merge them

The paper's deployed Stage-A is the **RandomForest `ptd_learned` line at 480 scenes**. The
`{900, 270, 1800, 160}` HistGBT counts belong to the **strict partition line** (`ptd_v3/v4/v6/v8`),
which the deployed acute run consumes only as an internal `v9stack` core surrogate. These are
different components. Do not sum them, and do not present either as "the ArchiTexture training set".

## Safe to publish

- **480** (RWTD Stage-A synthetic scenes), **1600** (STLD Stage-A), **30K/6K** (Swin-B encoder),
  **256** (rescue synthetic scenes), **9,740 / 38.05 / 29 / 51** (bank size statistics),
  **1084-D** descriptor.
- **Do not publish** `2200`, `520`, or `960` in any form. They are code defaults contradicted by the
  retained artifacts.
