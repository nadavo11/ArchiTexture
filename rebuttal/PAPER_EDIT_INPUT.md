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
- **Replace with two rows:**
  `RWTD deployed model & Swin-Base region encoder + learned merge/core + RWTD-only dense rescue \\`
  `STLD deployed model & PTD (STLD-parallel) region encoder + learned merge/core (Stage-A; no rescue) \\`

### A3. `sections/05_proposal_space_recovery.tex:38` — rescue sample count unverified
- **Current:** "the RWTD rescue bundle is trained on 256 PTD-only `repair_mix` samples"
- **Problem:** "256" is uncorroborated; the code default is **960**, and `s256` in the bundle name is
  an **image size**, not a count. (uncertain — `TRAINING_COUNT_PROVENANCE.md #3,#4`)
- **Replace with (count-free):** "the RWTD rescue bundle is trained on PTD-only `repair_mix` samples
  (image size 256) that inject explicit under-coverage cores and hard wrong-side decoys" — or restore
  a specific count **only** after confirming it against the (currently absent) rescue metrics file.

---

## B. Should-reconcile edits (clarity / completeness)

### B1. `tables/compact_repro.tex:8` — STLD supervision naming
- Align "Brodatz-native synthetic supervision" with §05:38 "1600 PTD-only MPEG7-shape synthetic
  layouts". Pick one consistent description of the STLD synthetic source. (uncertain)

### B2. §05 — mention the v9stack core surrogate (optional, for auditability)
- The deployed RWTD acute run scores rescue candidates with a HistGB `v9stack` surrogate
  (`ptd_v4_set`/`v6`/`v8`). The paper describes only the RF core. A one-clause footnote ("the deployed
  rescue decision additionally scores candidates with a gradient-boosted core surrogate") closes the
  gap without complicating the narrative. (strongly supported — deployment `summary.json:core_surrogate=v9stack`)

### B3. Feature-probe controls (if the rebuttal adds them)
- If DINOv2 / CLIP / RGB-Lab-Gabor / random controls (`control_feature_probe.py`) are cited, present
  them as **diagnostic controls**, protocol identical to the SAM2/SAM3 probe (coarse `fpn_2`, K=2,
  flip-avg). Do **not** merge them into any proposal-space table. (verified — `ALGORITHM_TECHNICAL_SPEC.md §A`)

---

## C. Numbers the writing agent can quote safely (verified)

| Claim | Value | Source |
|---|---|---|
| RWTD full-256 (ArchiTexture) | 0.4611 mIoU / 0.6966 ARI | `official_eval_full256.json` |
| RWTD common-253 (ArchiTexture) | 0.4645 / 0.7013 | `official_eval_common253.json` |
| RWTD common-253 (TextureSAM) | 0.4684 / 0.6163 | `proposal_results.tex`; reused artifact |
| RWTD full-256 (SAM2.1-small) | 0.1615 / 0.2183 | `proposal_results.tex` |
| RWTD bank upper bound (common-253) | 0.5183 / 0.8580 | `oracle_recoverability.tex`; R01 |
| STLD all-200 / common-182 (ArchiTexture) | 0.6705/0.7249 · 0.7195/0.7791 | `direct_foreground_summary.json` |
| STLD common-182 (TextureSAM) | 0.5140 / 0.7526 | `stld_texturesam0p3_maskbank_summary.json` |
| ControlNet all-1742 (ArchiTexture Stage-A, invariant) | 0.6803 / 0.6039 | `comparison_summary.json` |
| CAID all-3104 (ArchiTexture Stage-A, invariant) | 0.6677 / 0.5745 | `caid_secondary.tex` (source dir off-disk) |
| Deployed RWTD encoder | Swin-B, 30K/6K, 224px, 512-D | checkpoint metadata + `release_manifest.json` (hash) |
| Descriptor | 1084-D = 60 handcrafted + 1024 PTD (512 region + 512 ring) | §05:17; `features.py` |

## D. Do NOT
- Do not add DeTexture ADE20K anywhere (cut from paper).
- Do not present the reconstructed v3/v4/v6/v8 bundles as the deployed bundle (they are a different
  artifact; see `canonical-method-rerun`).
- Do not claim full-pipeline reproducibility from the snapshot (bundles absent).
- Do not merge feature-probe and proposal-space numbers into one table.
- Do not quote the 900/270/1800/160 or 2200/520 counts as "the training set".
