# GAL RECOVERY — TRAINING REPRODUCIBILITY REPORT

Inference recovery and training recovery are separate gates. This classifies **training**.

## Evidence recovered (in-hand, verified)
| item | present | source |
|---|---|---|
| model family / architecture | yes | code + metrics JSONs (logreg_balanced, HistGBR, tree ranker) |
| hyperparameters & thresholds | yes | metrics JSONs (pair_thr 0.44; acute repair_mix, candidate_cls, oracle_safe_winner, repair_core_prob 0.85, ari_gain_weight 0.25, oracle_slack 0.01, …) |
| sample counts | yes | Stage-A 480; acute 256 (2223 train / 564 val pairs); v3 900; v6 1800; v8 160 |
| feature definitions | yes (line captures referenced) | `RECOVERED_ASSETS/search/*_feature_lines.txt` (referenced by Gal report) |
| training-scene generators | yes (code) | `texturesam_v2.ptd_*` synthetic compositors in recovered code |
| supervision source | yes | acute `supervision_source = gt`, `label_mode = oracle_safe_winner` |
| **scene / pair MANIFESTS** | **NO** | `NEVER FOUND` (searched artifacts/reports/experiments) |
| **encoder weight `.pt`** | **NO** | withheld (hash known) |
| exact env provenance for training | partial | env lock present; release-local dump `NEVER FOUND` |

## Classification: **T3 — inference reproducible (per Gal), training NOT reproducible**
Rationale:
- Exact **trained bundles + inference** are recovered and (Gal-attested) reproduce byte-identically —
  the T1/T2 vs T3 boundary hinges on whether training inputs+recipe are complete.
- The **recipe** (hyperparameters, generators, targets, counts) is recovered, but the **exact
  training data** — the cached synthetic scene/pair manifests that fix which 480 / 256 samples were
  used — is `NEVER FOUND`. Generators are deterministic given a seed + manifest; without the manifest
  (and without a recovered seed), an independent retrain cannot be guaranteed to reproduce the exact
  deployed bundles.

Not T1 (no verified clean retrain from documented raw inputs). Not T2 (manifests absent, so "all
assets exist" is false). Not T4 (we have far more than outputs — full recipe + code + hashes).

## What would raise T3 → T2 → T1
- **→ T2:** Gal supplies the scene/pair manifests (Q4) + training seed → all assets present.
- **→ T1:** an independent retrain from those manifests reproduces bundles matching the supplied
  weight hashes (or equivalent eval behavior within a predeclared tolerance).

## Checklist bearing
- Training reproducibility (end-to-end) must be reported as **partial** until manifests+seed arrive.
- Inference reproducibility from released checkpoints is **supportable once the withheld binaries are
  shipped and hash-verified** (currently blocked only by redistribution sanitization, not by absence).
