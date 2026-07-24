# Claim-Safety Matrix

**Branch:** `rebuttal/algorithm-variant-audit`. For each risky claim pattern: whether the current
paper makes it, file:line, why it is (un)supported, and exact replacement language. **Headline
finding: the main body (abstract, intro, §03–§08, `route_protocol`, `algorithm_box`) is already
careful and safe. The unsafe claims are concentrated in `tables/compact_repro.tex`.**

Confidence tags: *verified* / *strongly supported* / *uncertain* / *unrecoverable*.

> **Reconciliation update (post-`@c8a71316`, see `FINAL_RECONCILIATION.md`):** three claims below were
> tightened — the deployed **learner class** (item 0, new), the **encoder deployment** phrasing
> (item 4), and **CAID verifiability** (item 2). Anything naming RandomForest/HistGB as *the deployed*
> class, or the encoder as *runtime-deployed*, is now **blocked** (`WRITER_BLOCKED_FACTS.md`).

---

## Risky-pattern audit

### 0. "The deployed pair/core model is a RandomForest (or HistGradientBoosting)" — NEW, UNSAFE
- **Where it leaks:** paper §05:19,21 name **RandomForestClassifier / RandomForestRegressor**; the
  `@c8a71316` dossier called this "verified".
- **Why unsafe:** RandomForest describes the `ptd_learned` **generation**, which the deployed RWTD
  acute-rescue entry point **does not load**. The deployed path references a **HistGradientBoosting
  `v9stack`** surrogate (`summary.json:core_surrogate=v9stack`; `run_...rescue.py:1651-1652`), the
  retained core-mask **producer config is empty** (`margin_guard_sweep_swin256/` has 0 files), and
  **all bundles are absent**, so the exact deployed class is **unverifiable from serialized metadata**.
  → **UNSAFE / architecture-neutral required.** (contradicted + unverifiable — `FINAL_RECONCILIATION.md §1`)
- **Only verified class:** the rescue **switch** is logistic (`logreg_balanced`).
- **Replacement:** "a learned tabular compatibility model" + "a learned core-ranking model" + "a
  logistic rescue switch"; do **not** name the pair/core ensemble type.

### 1. "Same formulation / one identical model across all datasets"
- **Body:** NOT made. `route_protocol.tex` and `algorithm_box.tex` explicitly separate RWTD (full
  stack) from STLD/ControlNet/CAID (Stage-A). §05:23 "STLD and the appendix routes stop at Stage-A
  and never invoke this rescue layer." → **SAFE.** (verified)
- **Exception — `tables/compact_repro.tex:12`:** "RWTD/STLD deployed model & Swin-Base masked-region
  encoder with learned merge/core/**repair** modules." This lumps **RWTD and STLD into one model**
  and attributes the **repair (rescue)** layer to STLD. STLD is Stage-A (no rescue) and uses a
  *different* encoder. → **UNSAFE.** (verified — STLD `strict_ptd_learned/summary.json` has no
  rescue; ledger R10 STLD encoder = `khan_stld_parallel/.../ptd_encoder.pt`)
  - **Replacement:** split the row into two —
    `RWTD deployed model & Swin-Base region encoder + learned merge/core/rescue` and
    `STLD deployed model & PTD (STLD-parallel) region encoder + learned merge/core (Stage-A, no rescue)`.

### 2. "Full ArchiTexture on DeTexture / ControlNet / CAID"
- **Body:** NOT made. ControlNet/CAID labelled "Stage-A … supporting appendix"; DeTexture is absent
  from the paper entirely. → **SAFE.** (verified — §06:10; `caid_secondary.tex`, `controlnet_secondary.tex`;
  `grep -ri detexture paper/` = 0)
- **Guard:** do not add DeTexture rows to any paper table (they exist on disk but were cut).
- **NEW caveat (reconciliation):** the **CAID prediction artifacts are off-disk** in this checkout
  (`caid_eval_20260313` absent; feature-parity CSVs absent). CAID stays a **kept-appendix** dataset,
  but its numbers are **not independently verifiable here** — cite as *reported* breadth, not verified.
  A surviving summary number is not verification. (unverifiable — `FINAL_RECONCILIATION.md §2`)

### 3. "Complete reproducibility from the released snapshot"
- **Body:** NOT made; the paper says "evaluation only" and does not claim bundle-level reproducibility.
  → **SAFE as written.** But note it would be **false** if added: the deployed Stage-A/rescue bundles
  and the proposal bank are **absent** (only sha256 survive). (verified — `release_manifest.json`;
  empty bank dir) → **Keep any repro language scoped to "evaluation reproducible from retained
  masks", not "full pipeline reproducible from bundles".**

### 4. "Confirmed canonical Swin-B encoder" — TIGHTENED (identity vs use)
- **A. Identity — SAFE / verified.** `ptd_encoder_swinb_pre_ring.pt` hashes to `b0247179…`; metadata
  Swin-Base, 512-D, 224px, 30K/6K, 56 classes.
- **B. Use in the retained result — STRONGLY SUPPORTED, NOT runtime-verified.** The only link is
  `release_manifest.json`, co-located with the retained masks, which **declares** the Swin-B hash and
  **reproduces those masks' official eval**. The deployment `summary.json:ptd_checkpoint` is
  **redacted (path, not hash)** and the entry-point default is ConvNeXt → **no runtime trace.**
  → Safe phrasing: *"the retained RWTD release records a Swin-Base encoder"*; **UNSAFE** phrasing:
  *"the runtime-deployed encoder is Swin-Base (verified)"*. (`FINAL_RECONCILIATION.md §3`)
- **STLD:** `compact_repro.tex:12` extends "Swin-Base" to STLD → **UNSAFE** (STLD used the
  STLD-parallel PTD encoder). *(different checkpoint; arch not re-hashed here)*
- **Note vs `canonical-method-rerun`:** that branch's "do not claim Swin-B" was about the
  reconstructed v3/v4/v6/v8 **training** encoder — a different question from the release manifest's
  record of the retained inference encoder. Keep separate. (verified)

### 5. "Confirmed canonical ConvNeXt encoder"
- **Body:** NOT made. **Exception — `compact_repro.tex:9`:** "Encoder training data & 80,000 / 20,000
  images per synthetic source." **80K/20K is the ConvNeXt count**, which **contradicts** line 12's
  Swin-Base claim (Swin-B = **30K/6K**). → **UNSAFE / internally contradictory.** (verified — both
  checkpoints' metadata)
  - **Replacement:** `Encoder training data & Swin-Base RWTD encoder: 30,000 train / 6,000 val
    (56 PTD classes); ConvNeXt-tiny ablation encoder: 80,000 / 20,000.`

### 6. "Unified model / method" framing
- `sections/02_related_work.tex:8` "those two views are unified rather than treated as unrelated
  methods." This unifies the **framing** (two recoverability loci), not the implementation. → **SAFE**
  (framing), but a reader could over-read it. Optional softening: "unified under one recoverability
  framing" to avoid implying one model. (verified)

---

## Additional smaller inconsistencies to reconcile (not false, but loose)
| Item | File:line | Issue | Confidence |
|---|---|---|---|
| STLD supervision wording | `compact_repro.tex:8` ("Brodatz-native") vs §05:38 ("1600 PTD-only MPEG7-shape") | Brodatz vs MPEG7/PTD mismatch — name the same source consistently | uncertain |
| Rescue sample count | §05:38 ("256 … samples") | likely conflates `s256` image size; default is 960; not in any retained metrics | uncertain (see `TRAINING_COUNT_PROVENANCE.md`) |
| v9stack core surrogate | §05 (describes RF core only) | deployed acute run also uses HistGB v4/v6/v8 as a core surrogate; not mentioned | strongly supported (documentation gap, not false) |

---

## Bottom line
- **Must fix before submission:** (a) `compact_repro.tex` lines **9** and **12** (encoder count/identity
  contradiction; RWTD/STLD lumping; "repair" wrongly attributed to STLD); (b) **§05:19,21 model-class
  names** — replace RandomForest with architecture-neutral wording (item 0).
- **Must caveat:** encoder as *release-recorded* not *runtime-deployed* (item 4); **CAID numbers as
  reported, not verified** (item 2, artifacts off-disk).
- **Should reconcile:** rescue sample count (§05:38); STLD supervision wording (`compact_repro.tex:8`).
- **Everything else in the main body is safe** and already correctly hedged. The paper does **not**
  make the dangerous "one model on five datasets" or "full method everywhere" claims in its prose.
