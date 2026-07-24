# Paper-Edit Input (for the writing agent)

**Branch:** `rebuttal/algorithm-variant-audit`. This file does **not** edit the paper. It gives the
writing agent verified, sourced, drop-in language and a punch list. Every number is traceable to
`DATASET_VARIANT_MATRIX.csv` / the metrics JSONs cited. Confidence tags included.

---

## A. Must-fix edits (correctness)

### A1. `tables/compact_repro.tex:9` — encoder count contradiction
- **Current:** `Encoder training data & 80,000 train / 20,000 val images per synthetic source`
- **Problem:** 80K/20K is the **ConvNeXt-tiny** count; the deployed RWTD encoder is **Swin-B = 30K/6K**
  (verified from both checkpoints' metadata). Internally contradicts line 12.
- **Replace with:**
  `Encoder training data & RWTD Swin-Base encoder: 30{,}000 train / 6{,}000 val (56 PTD classes); ConvNeXt-tiny ablation encoder: 80{,}000 / 20{,}000`

### A2. `tables/compact_repro.tex:12` — RWTD/STLD lumped; "repair" wrongly on STLD; encoder wrong for STLD
- **Current:** `RWTD/STLD deployed model & Swin-Base masked-region encoder with learned merge/core/repair modules`
- **Problem:** STLD is **Stage-A (no rescue/repair)** and uses the **STLD-parallel PTD encoder**, not
  Swin-Base. (verified — STLD `strict_ptd_learned/summary.json`; ledger R10)
- **Replace with two rows (architecture-neutral learners; encoder framed as release-recorded):**
  `RWTD (retained release) & Swin-Base region encoder (release manifest) + learned merge/core + RWTD-only dense rescue \\`
  `STLD (retained release) & separate PTD (STLD-parallel) region encoder + learned merge/core (Stage-A; no rescue) \\`

### A3. `sections/05_proposal_space_recovery.tex:38` — rescue sample count unverified
- **Current:** "the RWTD rescue bundle is trained on 256 PTD-only `repair_mix` samples"
- **Problem:** "256" is uncorroborated; the code default is **960**, and `s256` in the bundle name is
  an **image size**, not a count. (uncertain — `TRAINING_COUNT_PROVENANCE.md #3,#4`)
- **Replace with (count-free):** "the RWTD rescue bundle is trained on PTD-only `repair_mix` samples
  (image size 256) that inject explicit under-coverage cores and hard wrong-side decoys" — or restore
  a specific count **only** after confirming it against the (currently absent) rescue metrics file.

### A4. §05:19,21 — do NOT name the deployed pair/core learner class (RandomForest)
- **Current:** "Proposal compatibility is learned with a RandomForestClassifier …" / "ranked by a
  RandomForestRegressor …".
- **Problem:** RandomForest describes the `ptd_learned` **generation**, which the deployed RWTD
  acute-rescue entry point **does not load**; the deployed path references a **HistGradientBoosting
  `v9stack`** surrogate, and the retained core-mask **producer config + all bundles are absent**, so
  the exact deployed class is **unverifiable**. (see `FINAL_RECONCILIATION.md §1`; `WRITER_BLOCKED_FACTS.md §1`)
- **Replace with (architecture-neutral):** "Proposal compatibility is learned with a **tabular
  classifier** …" / "candidates are ranked by a **learned core-ranking regressor** …". Keep the one
  verified class name — the rescue **switch** is a **logistic** classifier (`logreg_balanced`).

### A5. Encoder wording anywhere in the paper — identity vs deployment
- Safe: "a Swin-Base region encoder trained on 30,000/6,000 PTD images" (identity verified).
- **Do not** write "the runtime-deployed encoder is Swin-Base (verified)": there is no runtime hash
  trace; the link is the **release manifest** for the retained masks. Use "the retained RWTD release
  records a Swin-Base encoder". Never attribute Swin-Base to STLD. (see `FINAL_RECONCILIATION.md §3`)

---

## B. Should-reconcile edits (clarity / completeness)

### B1. `tables/compact_repro.tex:8` — STLD supervision naming
- Align "Brodatz-native synthetic supervision" with §05:38 "1600 PTD-only MPEG7-shape synthetic
  layouts". Pick one consistent description of the STLD synthetic source. (uncertain)

### B2. §05 — the v9stack core surrogate (do only architecture-neutral)
- The deployed RWTD acute run scores rescue candidates with a HistGB `v9stack` surrogate
  (`ptd_v4_set`/`v6`/`v8`) — verified from the entry point + `summary.json:core_surrogate=v9stack`.
  This is *distinct* from the `ptd_learned` RandomForest generation and should not be conflated with
  it. An optional architecture-neutral footnote ("the deployed rescue decision scores candidates with
  a learned core surrogate") closes the gap. Do not name the class as a headline method claim (the
  producer of the retained core masks is unverifiable). (see `FINAL_RECONCILIATION.md §1`)

### B3. Feature-probe controls (if the rebuttal adds them)
- If DINOv2 / CLIP / RGB-Lab-Gabor / random controls (`control_feature_probe.py`) are cited, present
  them as **diagnostic controls**, protocol identical to the SAM2/SAM3 probe (coarse `fpn_2`, K=2,
  flip-avg). Do **not** merge them into any proposal-space table. (verified — `ALGORITHM_TECHNICAL_SPEC.md §A`)

---

## C. Numbers the writing agent can quote safely (verified on disk)
*(Full safe/blocked split: `WRITER_SAFE_FACTS.md` / `WRITER_BLOCKED_FACTS.md`.)*

| Claim | Value | Source | Status |
|---|---|---|---|
| RWTD full-256 (ArchiTexture) | 0.4611 mIoU / 0.6966 ARI | `official_eval_full256.json` | verified |
| RWTD common-253 (ArchiTexture) | 0.4645 / 0.7013 | `official_eval_common253.json` | verified |
| RWTD common-253 (TextureSAM) | 0.4684 / 0.6163 | `proposal_results.tex`; reused artifact | verified |
| RWTD full-256 (SAM2.1-small) | 0.1615 / 0.2183 | `proposal_results.tex` | verified |
| RWTD bank upper bound (common-253) | 0.5183 / 0.8580 | `oracle_recoverability.tex`; R01 | verified |
| STLD all-200 / common-182 (ArchiTexture) | 0.6705/0.7249 · 0.7195/0.7791 | `direct_foreground_summary.json` | verified |
| STLD common-182 (TextureSAM) | 0.5140 / 0.7526 | `stld_texturesam0p3_maskbank_summary.json` | verified |
| ControlNet all-1742 (ArchiTexture Stage-A, invariant) | 0.6803 / 0.6039 | `comparison_summary.json` | verified |
| RWTD region encoder | Swin-B, 30K/6K, 224px, 512-D — **release-manifest-recorded** (hash-matched), not runtime-traced | checkpoint metadata + `release_manifest.json` | identity verified; use strongly supported |
| Descriptor | 1084-D = 60 handcrafted + 1024 PTD (512 region + 512 ring) | §05:17; `features.py` | verified |
| Rescue **switch** classifier | logistic (`logreg_balanced`) | deployment `summary.json` | verified |

**Do NOT quote without caveat** (moved out of the safe list this pass):
- CAID Stage-A `0.6677 / 0.5745` and CAID feature-parity numbers — **prediction artifacts off-disk**,
  not verifiable in this checkout (cite as reported appendix breadth only).
- Any specific deployed **pair/core learner class** (RandomForest/HistGB) — see A4 / `WRITER_BLOCKED_FACTS.md`.

## D. Do NOT
- Do not name RandomForest **or** HistGradientBoosting as *the deployed* pair/core class — use
  architecture-neutral wording (A4). The rescue switch = logistic is the only verified class.
- Do not phrase the encoder as runtime-deployed/verified; use "release records a Swin-Base encoder".
- Do not attribute Swin-Base or the rescue layer to STLD (STLD = separate encoder, Stage-A, no rescue).
- Do not add DeTexture ADE20K anywhere (cut from paper).
- Do not present the reconstructed v3/v4/v6/v8 bundles as the deployed bundle (different artifact).
- Do not claim full-pipeline reproducibility from the snapshot (bundles + bank absent).
- Do not present CAID numbers as verified (prediction artifacts off-disk).
- Do not merge feature-probe and proposal-space numbers into one table.
- Do not quote the 900/270/1800/160 or 2200/520 counts as "the training set".
