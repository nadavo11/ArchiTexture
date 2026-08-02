# Recovered Deployed Pipeline (from Gal sanitized recovery)

Source: `GAL_MACHINE_RECOVERY_SANITIZED.zip` (build 2026-07-28), integrity-verified 55/55 files.
Integrated on branch `gal-artifact-verification`.

**This directory contains VERIFIED TEXT ASSETS ONLY.** The sanitized package shipped **no runnable
binaries** — the deployed weights, proposal-bank masks, and prediction masks were withheld by the
source's redistribution sanitization (kept local-only). Their SHA-256 fingerprints are recorded so a
future shipment can be hash-verified.

Contents:
- `code/` — deployed pipeline source snapshot (no git history). Runner: `scripts/run_texturesam2_acute_learned_rescue.py`.
- `configs/` — release/audit summaries, per-image CSVs, lock manifests.
- `bundle_metrics/` — `*_metrics.json` (hyperparameters/thresholds; NOT weights).
- `environments/` — deployed env spec + lock (`openworldsam`, torch 2.5.1+cu121).
- `proposal_counts_by_stage.csv` — per-image stage counts + `final_source` (21/256 acute-rescued).
- `GAL_SUPPLIED_HASHES.sha256` / `LOCAL_VERIFIED_HASHES.sha256` — integrity pair.

**Not runnable as shipped.** To make it runnable, obtain the hash-named binaries listed in
`rebuttal/phase1/GAL_RECOVERY_FINAL_VERDICT.md` §"Request list", verify against the recorded hashes,
then run the acute runner per `RECOVERED_COMMANDS.md`. Remove no provenance; do not treat the withheld
assets as cleared for redistribution.
