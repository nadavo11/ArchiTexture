# AUTHOR INPUT REQUEST — MIQ-01 … MIQ-10

Precise, individually-actionable requests for information not recoverable from commit `5f5c7fdd`.
Each names the exact missing artifact, why it is missing, what it blocks, where we already looked,
what evidence would resolve it, and the resolution type (file / model bundle / proposal bank /
command / author factual answer).

---

## Group 1 — Missing proposal-bank assets

### MIQ-02 — Proposal-bank generation config + final bank + checksum
- **Missing:** the deployed proposal bank over the generated (PTD) scenes, plus the AMG/prompt-grid
  settings, source-root list, extraction command, and the bank's SHA-256.
- **Why missing:** `…/proposal-space-route/reports/strict_ptd_v11_multibank/overnight_multibank_promptstyle_fixed/`
  is an **empty directory** on disk; the oracle CSV's own `prompt_masks_root` points at it.
- **Blocks:** Exp 3 (supervision scaling), Exp 5 F1/F2/F3/F5/F6, Exp 4b top-k curve, and independent
  regeneration of Tables 2–3 and Sections 4–5.
- **Searched:** whole `proposal-space-route/reports` tree; `outputs/`, `results/`, `datasets/ptd`
  (images present, bank absent).
- **Acceptable evidence:** the mask bank directory (or archive) + its checksum, **or** the exact
  extraction command + config so it can be rebuilt deterministically.
- **Resolution type:** proposal bank **and/or** command.

---

## Group 2 — Missing encoder / model bundles

### MIQ-06 — PTD encoder architecture + checkpoint (also STLD scene manifest)
- **Missing:** the PTD encoder architecture + serialized checkpoint referenced as `ptd_encoder_ckpt`,
  and the STLD scene manifest/count.
- **Why missing:** path is REDACTED in deployment summaries (e.g.
  `final_round_learned_single_selector_stld/…summary.json`); checkpoint not on disk.
- **Blocks:** Exp 3, Exp 5 F5/F6, and the full STLD spec (encoder arch is the one open STLD field).
- **Searched:** STLD + release summaries, `outputs/`, `results/`.
- **Acceptable evidence:** encoder architecture name/config + checkpoint file (or hash + load code);
  STLD manifest CSV or image-id list (200 images / common-182).
- **Resolution type:** model bundle + file.

### MIQ-01 — Deployed pair/merge learner bundle + SHA-256
- **Missing:** the serialized deployed pair/merge (grouping) learner that produced the retained RWTD
  core masks.
- **Why missing:** `margin_guard_sweep_swin256/margin_0p0/masks` is empty; the producer config is
  absent. Class is known (HistGradientBoostingClassifier from faithful reconstruction) but the
  **producer** bundle is unverified.
- **Blocks:** Table 2/3 pair-model identity; full Method reproducibility.
- **Searched:** `results/canonical_method_rerun_2026_07_24/artifacts/` (reconstructions only),
  release audit tree.
- **Acceptable evidence:** the serialized bundle + hash, or confirmation that a listed reconstruction
  IS the deployed artifact (with matching hash).
- **Resolution type:** model bundle.

### MIQ-04 — Rescue gain-model bundle
- **Missing:** serialized rescue gain model (`24855a18…`).
- **Why missing:** bundle absent; only the training default is retained.
- **Blocks:** repair gain-model identity/params.
- **Searched:** release audit + reconstruction artifacts.
- **Acceptable evidence:** the bundle + hash.
- **Resolution type:** model bundle.

### MIQ-07 — Single-selector bundle hash
- **Missing:** serialized single-selector bundle / hash.
- **Why missing:** `summary.json:ptd_checkpoint` redacted (class + 16-D schema recovered from
  reconstruction, but not the deployed serialized identity).
- **Blocks:** Section 5 reproducibility.
- **Searched:** deployment summaries, reconstruction artifacts.
- **Acceptable evidence:** the bundle + hash.
- **Resolution type:** model bundle.

---

## Group 3 — Missing training metadata

### MIQ-03 — Repair-candidate dense generator + candidate manifest
- **Missing:** the dense repair-candidate generator, its fallback, and the audit-cases candidate
  manifest.
- **Why missing:** `--v9-masks-root` dir empty; run args not retained.
- **Blocks:** the optional-repair method description, Figure 1, best-combination provenance.
- **Searched:** release audit `diagnostics/audit_cases`, reports tree.
- **Acceptable evidence:** generator command/config + candidate manifest CSV.
- **Resolution type:** command + file.

### MIQ-05 — Deployed rescue training sample count
- **Missing:** the number of training samples used for the deployed rescue model.
- **Why missing:** not recorded in deployment metadata; the paper's "256" is image size (`s256`),
  not a sample count.
- **Blocks:** supervision-disclosure sentence in the Method section.
- **Searched:** deployment summaries, training-count provenance doc.
- **Acceptable evidence:** a single integer confirmed by the authors (or training log).
- **Resolution type:** author factual answer.

---

## Group 4 — Missing secondary-dataset provenance

### MIQ-08 — CAID prediction artifacts
- **Missing:** CAID masks/CSVs (`caid_eval_20260313`).
- **Why missing:** off-disk.
- **Blocks:** CAID appendix verification.
- **Searched:** `outputs/`, submission tree.
- **Acceptable evidence:** the prediction masks + per-image CSV + evaluator output.
- **Resolution type:** file.

### MIQ-09 — Default-SAM 253 qualitative source panel
- **Missing:** the retained qualitative source panel for the default-SAM 253 comparator (Q022).
- **Why missing:** numeric recovered; the visualization was not retained.
- **Blocks:** a figure source panel only (no numeric impact).
- **Searched:** `outputs/rebuttal/default_sam_fixed253/`, viz dirs.
- **Acceptable evidence:** the rendered panel, or authorization to re-render from retained masks
  (Rerun-required, render only).
- **Resolution type:** file (or a render command).

### MIQ-10 — ADE20K refined-crop manifest reconciliation
- **Missing:** the crop-selection manifest reconciling the two ADE20K populations (unified 56-crop
  vs paper_repro validation partition).
- **Why missing:** conflicting legacy populations; original selection manifest off-disk.
- **Blocks:** any ADE20K **quantitative** result — **currently recommended for REMOVAL** (SF-07), so
  this is optional unless the authors want to retain a quantitative ADE20K number.
- **Searched:** `results/unified_stage_a_4datasets/detexture_ade20k_56/`, paper_repro external routes.
- **Acceptable evidence:** the exact crop manifest + evaluator output for one chain.
- **Resolution type:** file (optional).

---

## Group 5 — Accepted limitations (no resolution required for the paper)
- **Learned-method seed variance (SF-04):** no seed-specific reruns on disk; report as a limitation
  rather than requesting artifacts, unless the pipeline is unblocked (then rerun with retained seeds).
- **Top-k (k∈{1,3,5,10}) availability curve (SF-06):** depends on MIQ-02; if the bank is not
  provided, accept as a limitation and report only the fixed top-k union already retained.
- **ADE20K quantitative (MIQ-10 / SF-07):** accepted as **removed**; no action needed unless the
  authors specifically want it back.

---

### Priority for unblocking the most experiments at once
Providing **MIQ-02 (bank) + MIQ-06 (encoder)** simultaneously unblocks Exp 3, Exp 5 F5/F6, and the
top-k curve. Everything else is per-item disclosure (bundles/hashes/counts) or an author factual
answer.
