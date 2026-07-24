# Final Reconciliation Pass

**Branch:** `rebuttal/algorithm-variant-audit` (reconciling `@c8a71316`) · **Date:** 2026-07-24
**Scope:** reconciliation only — no new experiments, no paper edits. Resolves three contradictions in
the dossier before it goes to the writing agent. Read-only evidence: `rebuttal/canonical-method-rerun@a02fec83`.

> **This file supersedes the model-class statements in `ALGORITHM_TECHNICAL_SPEC.md §B.2` and
> `ALGORITHM_PLAIN_LANGUAGE.md §4` where they say "RandomForest … (verified)".** Those describe the
> `ptd_learned` generation, not the retained RWTD prediction path. See §1 below and
> `WRITER_BLOCKED_FACTS.md`.

---

## 1. Learner classes — CONTRADICTION RESOLVED (toward "unknown / architecture-neutral")

### What the retained RWTD prediction path actually references (traced, not inferred)
The deployed run is `run_texturesam2_acute_learned_rescue.py`; its retained output is
`release_swinb_full256_audit/texturesam2_acute_learned_rescue/` with `summary.json`.

| Stage | Class the retained path references | Evidence | Verifiable from serialized metadata? |
|---|---|---|---|
| Pair / merge (core-mask **producer**) | **UNKNOWN** | v9 core masks are **precomputed** (`--v9-masks-root = margin_guard_sweep_swin256/margin_0p0/masks`), and **that directory is empty on disk** — the producing config is absent | **No** — producer bundle absent |
| Core / partition **surrogate** in the deployed rescue decision | **HistGradientBoosting** (`ptd_v4_set` + `ptd_v6_coverage` + `ptd_v8_partition`) | `summary.json:core_surrogate="v9stack"`; entry point loads `PTDV4SetScorer`/`PTDV6CoverageScorer` (`run_...rescue.py:1651-1652`); those classes are `HistGradientBoosting*` (`ptd_v4_set.py:379`, `ptd_v6_coverage.py:531`, `ptd_v8_partition.py:901,932`) | class known from **source**, but the deployed **bundle is absent** → not from metadata |
| Rescue classifier | **LogisticRegression** (`logreg_balanced`) | `summary.json:cls_model="logreg_balanced"` | bundle absent → not from metadata |
| Rescue gain model | HistGradientBoostingRegressor (**strongly supported, not verified**) | training default in `run_...rescue.py`; deployed bundle `24855a18…` **absent** | **No** |

### Reconciliation with the earlier audit
- The earlier provenance audit (`canonical-method-rerun`) is **correct**: the deployed acute-rescue
  path is **HistGradientBoosting** (the `v3/v4/v6/v8` line) + logistic regression, and **RandomForest
  is a different generation** (`ptd_learned` / `ptd_learned_swinb_pre_ring`, 480 samples), which the
  deployed entry point **does not import**.
- The `@c8a71316` dossier over-read the paper's §05 "RandomForest" prose (which describes
  `ptd_learned.py`) as the *verified deployed* class. It is not: the entry point loads the HistGB
  v9stack, and `ptd_learned` is never loaded by it.

### Do HistGBT and RandomForest correspond to different experiment generations? — **YES**
| Generation | Classes | Bundles | In deployed RWTD acute path? |
|---|---|---|---|
| `ptd_learned` / `ptd_learned_swinb_pre_ring` (Stage-A, 480) | **RandomForest** pair + RF regressor | `ptd_learned_swinb_pre_ring.pkl` (absent) | **not loaded** by the acute entry point |
| `ptd_v3/v4/v6/v8` strict partition (900/270/1800/160) | **HistGradientBoosting** | `ptd_v{4,6,8}_*_sanitized.pkl` (absent) | **yes**, as `v9stack` core surrogate |

### Verdict
**The exact learner class that produced the retained RWTD core masks cannot be verified** (producer
config empty; all bundles absent; no serialized-object metadata available). What *is* traceable:
the deployed rescue decision uses a **HistGradientBoosting** core surrogate and a **logistic**
switch classifier. → **Manuscript must use architecture-neutral wording** (e.g. "a learned tabular
compatibility model and a learned core-ranking model, with a logistic rescue switch"), and must
**not** state RandomForest as the deployed class. See `PAPER_EDIT_INPUT.md` A4/A5 and
`WRITER_BLOCKED_FACTS.md`.

---

## 2. Dataset retention — CONTRADICTION RESOLVED (two independent axes)

The keep/remove decision runs on **paper membership**, which is a *different axis* from **on-disk
prediction-artifact availability**. Conflating them caused the apparent CAID-vs-DeTexture tension.

| Dataset | Result artifact | Prediction artifact on disk? | Evaluator | Subset / count | Variant | Coverage | Linked paper row | **Decision** |
|---|---|---|---|---|---|---|---|---|
| **RWTD** | `official_eval_{full256,common253}.json` | **YES** (masks `official_export*`) | official no-agg invariant | 256 / 253 | Full stack | 256/256, 253/256 | `proposal_results.tex`, `oracle_recoverability.tex` | **KEEP MAIN** |
| **STLD** | `direct_foreground_summary.json` | **YES** (`eval/strict_ptd_learned/masks`) | direct-foreground | 200 / 182 | Stage-A | 200/200 | `proposal_results.tex` | **KEEP MAIN** |
| **ControlNet** | `comparison_summary.json` | **YES** (`full_0p3/.../masks`) | partition-invariant | 1742 / 1739 | Stage-A | 1742/1742 | `controlnet_secondary.tex` | **KEEP APPENDIX** |
| **CAID (proposal)** | `caid_secondary.tex` numbers; ledger S02 path | **NO** (`caid_eval_20260313` not on disk) | partition-invariant | 3104 / 3063 | Stage-A | 3104/3104 | `caid_secondary.tex` | **KEEP APPENDIX (numbers UNRESOLVED for verification)** |
| **CAID (feature)** | `feature_parity.tex` | **NO** (site-bundle CSVs off-disk); only single-image fixtures | invariant | 3104 | feature probe | — | `feature_parity.tex` | **KEEP APPENDIX (diagnostic; UNRESOLVED for verification)** |
| **DeTexture ADE20K** | `bundle_detexture_fc_eval/summary.json`; `two_mask_partition_summary.json` | **YES** (on disk) | partition-invariant | 56 | probe + Stage-A | 56/56 | **none** | **REMOVE** (not in paper) |

### Why the earlier audit and this one differ
- The earlier `canonical-method-rerun` "leave CAID aside" was a **scope decision for the bundle
  reconstruction**, not a paper-retention decision. It never said "remove CAID from the paper."
- This audit's keep/remove is **paper membership**: CAID *is* cited (`caid_secondary`, `feature_parity`);
  DeTexture is *not* cited anywhere in `paper/`. So CAID = keep-appendix, DeTexture = remove — even
  though DeTexture has **more** on-disk artifact support than CAID. The two are on different axes.
- **Key caveat (was under-stated before):** CAID's prediction artifacts are **off-disk**, so its
  paper numbers are **strongly supported by the paper/ledger but not independently verifiable in this
  checkout**. A surviving summary number is **not** full verification. Mark CAID rows accordingly.

---

## 3. Encoder linkage — CONTRADICTION RESOLVED (identity vs use separated)

- **A. Checkpoint identity — VERIFIED.** `ptd_encoder_swinb_pre_ring.pt` hashes to
  `b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c`; metadata
  `swin_base_patch4_window7_224`, 512-D, 224px, train 30000 / val 6000, 56 classes. *(verified)*
- **B. Use in the retained RWTD prediction — STRONGLY SUPPORTED (documentary), NOT runtime-traced.**
  The link is `release_swinb_full256_audit/release_manifest.json`, which is co-located with the
  retained masks, **declares** `ptd_encoder_checkpoint.sha256 = b0247179…`, and **reproduces the exact
  official eval numbers** of those masks (`0.46110/0.69658`, `0.46447/0.70131`). The deployment
  `summary.json:paths.ptd_checkpoint` is **redacted (path, not hash)**, and the entry-point *default*
  is ConvNeXt — so there is **no runtime hash trace**; the manifest is the binding evidence.
- **Verdict:** state as **"the retained RWTD release records a Swin-Base region encoder (release
  manifest, hash-matched)"** — strongly supported. Do **not** phrase as runtime-verified
  "deployed encoder." It is above "historically referenced" (a direct release-record link exists) but
  below "runtime-verified." → `WRITER_SAFE_FACTS.md` carries the identity + release-record framing;
  `WRITER_BLOCKED_FACTS.md` carries the "runtime-deployed" phrasing as blocked.

---

## 4. Training counts — families kept separate (reaffirmed)

| Count | Component | Unit | Generation | Safe to publish? |
|---|---|---|---|---|
| 480 | `ptd_learned` Stage-A (RWTD) | synthetic scenes | RandomForest gen | **yes** (verified metrics JSON) |
| 1600 | `ptd_learned_split` Stage-A (STLD) | synthetic scenes | RandomForest gen | **yes** |
| 900 / 270 / 1800 / 160 | `ptd_v3 / v4 / v6 / v8` | synthetic scenes | HistGB strict-partition gen | **caution** — v9stack surrogate; not "the training set"; reconstructed on `canonical-method-rerun` |
| ~2200 | `synthetic-samples-v3` default | synthetic scenes | runner default | **no** (not the retained count; deployed v3=900) |
| ~520 | `synthetic-samples-v8` default | synthetic scenes | runner default | **no** (deployed v8=160; also v8 `max_iter=520` — different 520) |
| ~960 | rescue `--synthetic-samples` default | synthetic scenes | rescue | **no** — deployed count unrecorded; paper "256" unverified |
| 30 000 / 6 000 | **Swin-B** encoder train/val | PTD images | Swin-B gen (deployed) | **yes** (checkpoint metadata) |
| 80 000 / 20 000 | **ConvNeXt-tiny** encoder train/val | PTD images | ConvNeXt gen (ablation/default) | **yes** (as ablation encoder) |

**Never merge these** into one "training set" figure. Full detail: `TRAINING_COUNT_PROVENANCE.md`.

---

## 5. Status of the three contradictions

| # | Contradiction | Status | Resolution |
|---|---|---|---|
| 1 | Learner classes (RF vs HistGB) | **RESOLVED** | Deployed path = HistGB v9stack + logistic; RF is a different generation not loaded; exact producer class **unknown** → architecture-neutral wording |
| 2 | Keep CAID / remove DeTexture | **RESOLVED** | Decision = paper membership; CAID kept-appendix but **numbers unverified (off-disk)**; DeTexture removed (not in paper) |
| 3 | Encoder linkage | **RESOLVED** | Identity **verified**; use **strongly supported via release manifest**, not runtime-traced |

**Remaining unresolved (data-limited, not contradictions):** exact deployed pair/core learner class;
deployed rescue sample count; CAID prediction-artifact verification; STLD-parallel encoder arch. All
routed to `WRITER_BLOCKED_FACTS.md`.
