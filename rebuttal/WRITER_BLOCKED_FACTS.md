# Writer-Blocked Facts

**Branch:** `rebuttal/algorithm-variant-audit`. Every fact that is **uncertain, unverifiable, or
disputed** and therefore **must not be stated in the paper without qualification (or at all).** Each
carries the reason and, where possible, safe alternative wording. Blocking cause tags: *unverifiable
(artifact absent)*, *contradicted*, *uncertain*, *not-in-paper*.

---

## 1. Model / learner classes — BLOCKED (do not name a specific class as deployed)
| Blocked statement | Cause | Safe alternative |
|---|---|---|
| "The pair/merge model is a RandomForestClassifier" (as the **deployed** class) | *contradicted / unverifiable* — deployed acute path loads the **HistGB v9stack**, not `ptd_learned`; and the core-mask **producer config is absent** (`margin_guard_sweep_swin256` empty); all bundles absent | "a learned tabular compatibility model" |
| "The core scorer is a RandomForestRegressor" (as deployed) | same | "a learned core-ranking model" |
| "The core surrogate is HistGradientBoosting" (as a headline method claim) | *uncertain* — true of the deployed **rescue surrogate** (`core_surrogate=v9stack`, verified from entry point/source) but the **producer of the retained core masks is unknown** | keep architecture-neutral; if needed, footnote "the deployed rescue decision scores candidates with a gradient-boosted core surrogate" |
| "The rescue gain model is a HistGradientBoostingRegressor" | *unverifiable (artifact absent)* — training default only; deployed bundle `24855a18…` absent | "a learned gain model" |
| Any claim that RandomForest and HistGB are the *same* deployed stack | *contradicted* — they are **different experiment generations** (`ptd_learned` 480 vs `ptd_v*` 900/270/1800/160) | keep them distinct; do not merge |

**Verified and NOT blocked:** the rescue **switch** classifier is logistic (`logreg_balanced`,
`summary.json`); the decision rule is `candidate_cls` under `oracle_safe_winner` labels.

## 2. Encoder claims — BLOCKED phrasings
| Blocked statement | Cause | Safe alternative |
|---|---|---|
| "The **deployed/runtime** RWTD encoder is Swin-Base (verified)" | *uncertain* — no runtime hash trace; deployment `summary.json:ptd_checkpoint` is redacted; entry-point default is ConvNeXt | "the retained RWTD release **records** a Swin-Base encoder (release manifest, hash-matched)" |
| "STLD uses the Swin-Base encoder" | *contradicted* — STLD uses the STLD-parallel PTD encoder | "STLD uses a separate PTD encoder" |
| "Swin-Base is the canonical ArchiTexture encoder" | *uncertain* — `canonical-method-rerun` found no canonical-encoder claim for the reconstructed bundles | name it per-route; do not globalize |

## 3. Training counts — BLOCKED
| Blocked statement | Cause | Safe alternative |
|---|---|---|
| "The RWTD rescue bundle was trained on 256 samples" | *uncertain* — unverified; default is 960; `s256` = image size | "PTD-only `repair_mix` samples (image size 256)" — no count |
| "ArchiTexture is trained on 900/270/1800/160 (or 2.2K/520) samples" | *contradicted / not-the-training-set* — those are the strict HistGB line / runner defaults, not the deployed Stage-A | quote 480 (RWTD Stage-A) / 1600 (STLD Stage-A) only |
| "The encoder was trained on 80K/20K images" (as the RWTD encoder) | *contradicted* — 80K/20K is ConvNeXt; the RWTD Swin-B encoder is 30K/6K | attribute counts to the correct encoder |

## 4. Dataset rows — BLOCKED / caveated
| Blocked statement | Cause | Safe alternative |
|---|---|---|
| "CAID Stage-A result (0.6677/0.5745) is verified" | *unverifiable (artifact absent)* — `caid_eval_20260313` not on disk; only the paper number + ledger survive | "reported CAID Stage-A breadth check (appendix); prediction artifact not retained in this snapshot" |
| "CAID feature-parity numbers are verified" | *unverifiable* — site-bundle CSVs off-disk; only single-image fixtures on disk | cite as archived diagnostic parity |
| Any DeTexture ADE20K result as a paper finding | *not-in-paper* — DeTexture is absent from `paper/` | omit entirely |
| "The feature-parity SAM2/SAM3 aggregates are verified here" | *unverifiable* — archived site bundle off-disk | cite as archived diagnostic |

## 5. Reproducibility — BLOCKED
| Blocked statement | Cause | Safe alternative |
|---|---|---|
| "The full pipeline is reproducible from the released snapshot" | *unverifiable (artifacts absent)* — proposal bank dir empty; Stage-A + rescue bundles absent (only sha256 in the manifest) | "the retained RWTD masks and their official evaluation are reproducible; the training bundles and proposal bank are not retained in this snapshot" |
| "The reconstructed v3/v4/v6/v8 bundles reproduce the deployed result" | *contradicted* — different artifacts (different hashes); see `canonical-method-rerun` | do not equate reconstruction with the deployed bundle |

---

**Rule for the writing agent:** if a statement about a model class, encoder deployment, count,
CAID/DeTexture number, or reproducibility is not in `WRITER_SAFE_FACTS.md`, treat it as blocked and
either omit it or use the architecture-neutral / caveated alternative above.
