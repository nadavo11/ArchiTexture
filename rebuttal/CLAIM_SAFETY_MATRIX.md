# Claim-Safety Matrix

**Branch:** `rebuttal/algorithm-variant-audit`. For each risky claim pattern: whether the current
paper makes it, file:line, why it is (un)supported, and exact replacement language. **Headline
finding: the main body (abstract, intro, §03–§08, `route_protocol`, `algorithm_box`) is already
careful and safe. The unsafe claims are concentrated in `tables/compact_repro.tex`.**

Confidence tags: *verified* / *strongly supported* / *uncertain* / *unrecoverable*.

---

## Risky-pattern audit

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

### 3. "Complete reproducibility from the released snapshot"
- **Body:** NOT made; the paper says "evaluation only" and does not claim bundle-level reproducibility.
  → **SAFE as written.** But note it would be **false** if added: the deployed Stage-A/rescue bundles
  and the proposal bank are **absent** (only sha256 survive). (verified — `release_manifest.json`;
  empty bank dir) → **Keep any repro language scoped to "evaluation reproducible from retained
  masks", not "full pipeline reproducible from bundles".**

### 4. "Confirmed canonical Swin-B encoder"
- **RWTD:** the deployed RWTD encoder **is** Swin-B, **hash-verified** (`b0247179…` in
  `release_manifest.json` = `ptd_encoder_swinb_pre_ring.pt`). So "RWTD uses a Swin-Base encoder" is
  **SAFE / verified.**
- **STLD:** `compact_repro.tex:12` extends "Swin-Base" to STLD → **UNSAFE** (STLD used the
  STLD-parallel PTD encoder). *(verified encoder is a different checkpoint; its arch not re-hashed here)*
- **Note vs `canonical-method-rerun`:** that branch concluded "do not claim Swin-B" **for the
  reconstructed v3/v4/v6/v8 bundles** (a training-encoder question). It does **not** contradict the
  hash-verified fact that the *deployed RWTD inference* used Swin-B. Keep the two separate. (verified)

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
- **Must fix before submission:** `compact_repro.tex` lines **9** and **12** (encoder count/identity
  contradiction; RWTD/STLD lumping; "repair" wrongly attributed to STLD).
- **Should reconcile:** rescue sample count (§05:38); STLD supervision wording (`compact_repro.tex:8`).
- **Everything else in the main body is safe** and already correctly hedged. The paper does **not**
  make the dangerous "one model on five datasets" or "full method everywhere" claims in its prose.
