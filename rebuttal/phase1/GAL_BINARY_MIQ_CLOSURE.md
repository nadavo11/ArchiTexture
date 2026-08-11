# MIQ & AUTHOR-INPUT CLOSURE (post binary handoff)

Labels: `CLOSED BY GAL HANDOFF` / `CLOSED BY REPRODUCTION` / `STILL MISSING` / `NO LONGER RELEVANT`.

| MIQ | Item | Status | Evidence |
|---|---|---|---|
| MIQ-01 | Deployed pair/merge learner bundle + SHA-256 | **CLOSED BY GAL HANDOFF** | v3 `ptd_v3_graph_bundle_sanitized.pkl` `39a0421f…` (pair_model HGB + score_model) + Stage-A `a7cbaf62`; producer confirmed by byte-identical reproduction |
| MIQ-02 | Exact proposal bank + checksum | **CLOSED BY GAL HANDOFF** | exact deployed bank recovered, 9,740 masks, content digest `bbee5007…` reproduced; composition documented (multibank merge). Asset+checksum in hand |
| MIQ-03 | Repair-candidate dense generator + v9-masks-root + candidate manifest | **CLOSED BY REPRODUCTION** | `v9_masks/` (`35f9975d…`) + rescue generator code + `trace_448` full candidate manifest; reproduced |
| MIQ-04 | Rescue gain model bundle (`24855a18…`) | **CLOSED BY GAL HANDOFF** | rescue bundle recovered, hash matches; `reg_model` HGBR + `cls_estimator` logreg inspected |
| MIQ-05 | Deployed rescue training sample count | **CLOSED BY GAL HANDOFF** | rescue metrics `synthetic_samples_generated=256`, `synthetic_samples_target=256` → count = 256 (confirmed) |
| MIQ-06 | STLD encoder architecture + STLD scene manifest | **STILL MISSING** | handoff is RWTD-only (no STLD). Encoder checkpoint already recovered (`b0247179`); STLD arch/manifest remain open |
| MIQ-07 | Single-selector bundle/hash | **CLOSED BY GAL HANDOFF** | v4 `ptd_v4_set_bundle_sanitized.pkl` `ae7b6cf5…`, 16-D selector confirmed |
| MIQ-08 | CAID prediction artifacts | **STILL MISSING** | not in handoff (RWTD-only) |
| MIQ-09 | Default-SAM qualitative source panel (render) | **NO LONGER RELEVANT** | render task, not a binary-handoff item; numeric already recovered |
| MIQ-10 | ADE20K refined-crop manifest reconciliation | **NO LONGER RELEVANT** | recommend removal per prior manifest; out of handoff scope |

## Scientific flags
- **SF-10** (learner reproducibility limit): **superseded/retracted** — deployed method reproduces
  byte-identically from exact binaries; SF-10 was a false negative (reconstructed pipeline). See
  `GAL_RECOVERY_SCIENTIFIC_DISCREPANCIES.md` D-1 and `GAL_BINARY_SCIENTIFIC_DISCREPANCY.md`.

## Author-input items now resolved
Q-bundle-identity, Q-bank-identity, Q-rescue-identity, Q-selector-identity → **all resolved by the
recovered, hash-verified binaries**. Remaining author-input: STLD spec (MIQ-06), CAID artifacts
(MIQ-08), and the training scene/pair manifests + seed + literal launch line (provenance only).
