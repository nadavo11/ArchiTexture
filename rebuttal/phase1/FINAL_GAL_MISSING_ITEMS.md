# FINAL GAL MISSING ITEMS

Only facts that remain impossible to establish after the binary handoff. Everything required for
**exact deployed inference** is present and verified; the items below are provenance/scope gaps.

## Training-provenance (blocks end-to-end retraining only; T3)
1. **Exact acute (256) + Stage-A (480) synthetic scene/pair manifests** — `NEVER FOUND` (handoff
   `configs/MISSING_ASSETS.md`). Without them the exact training-data instance can't be regenerated.
2. **Training seed** used for the deployed bundles — not serialized; deployed value unproven.

## Release provenance (does not block replay)
3. **Literal deployed launch argv** — `NEVER FOUND`; reconstructed command is STRONGLY SUPPORTED.
4. **Release-local environment dump** (pip freeze / container digest) — `NEVER FOUND`; the packed
   `openworldsam` env reproduces outputs but its literal-original linkage is unproven.
5. **Exact git commit** of the deployment tree — `NEVER FOUND` (tree was untracked).

## Out-of-scope for this RWTD handoff (separate assets)
6. **STLD** encoder architecture description + STLD scene manifest (MIQ-06) — no STLD content shipped.
7. **CAID** prediction artifacts (MIQ-08) — not shipped.

None of items 1–7 block the deployed RWTD inference reproduction. Items 1–2 keep training
reproducibility at **T3**. Items 6–7 are addressed by their own (non-RWTD) asset requests if the paper
needs them promoted.
