# GAL — TRAINING REPRODUCIBILITY REPORT (post binary handoff)

Inference reproducibility is now established (see GAL_EXACT_INFERENCE_REPRODUCTION_REPORT). This report
covers **training** only — a separate gate.

## What the handoff provides for training
| item | present | source |
|---|---|---|
| scene/union generators | yes (code) | `code/texturesam_v2/ptd_v8_partition.py` (`_compose_synthetic_target_union`, `_make_synthetic_proposals_union`), `ptd_v4_set.py`, `run_texturesam2_acute_learned_rescue.py` |
| learner classes + hyperparameters | yes | bundles + metrics JSONs (HGB/logreg; pair_thr 0.44; v4 0.30; v6 0.35; v8 0.41; rescue candidate_cls, oracle_safe_winner, repair_core_prob 0.85, ari_gain_weight 0.25, oracle_slack 0.01) |
| sample counts | yes | Stage-A 480; acute 256 (2223 train/564 val pairs); v3 900; v6 1800; v8 160 |
| supervision source | yes | acute `supervision_source=gt`, `label_mode=oracle_safe_winner` |
| model/threshold-selection rules | yes (code) | selector thresholds + teacher gates in runner argparse |
| train/val split rule | yes (code) | `split_ptd_entries(val_fraction, split_seed)` |
| **exact scene/pair MANIFESTS** | **NO** | `configs/MISSING_ASSETS.md`: `NEVER FOUND` |
| **exact training seed used for the deployed bundles** | **NO** | not serialized in bundles; runner default 1337 but deployed value unproven |
| PTD texture library (`ptd_root`) | yes (local) | `datasets/ptd/extracted` (4,219) |

## Classification: **T3 — exact inference reproducible; training incomplete**
- Exact deployed bundles run and reproduce byte-identical outputs (T-boundary is training, not inference).
- The training **recipe** is fully recovered, but the exact **training data instance** (which composited
  scenes/pairs) and the **seed** that produced the deployed bundles are `NEVER FOUND`. The generators are
  deterministic **given a seed + manifest**; absent both, an independent retrain cannot be guaranteed to
  regenerate the identical bundles.
- Confirmed once more (see GAL_METHOD_RECONSTRUCTION_AUDIT): the recipe is the **same synthetic-PTD
  family** already shown not to transfer numerically to the deployed instance when retrained from scratch.

Not T1 (no verified identical retrain). Not T2 (manifests+seed absent → assets incomplete). Not T4 (we
have full recipe + code + runnable binaries, far beyond outputs).

## Retraining smoke — deliberately NOT launched
Per mandate §12/§13 ("do not launch a huge retraining campaign… documentation closure, not another
research campaign") and the standing "do not retrain" instruction: since exact inference is reproduced
from the deployed binaries and training manifests+seed are missing (so an identical retrain is
impossible), a retraining smoke would only produce a **new reconstruction**, not the deployed bundles.
It is not run. Supervision scaling (§13) stays a documented limitation for the same reason.

## To raise T3→T2→T1
- **→ T2:** Gal supplies the acute (256) + Stage-A (480) scene/pair manifests **and** the training seed.
- **→ T1:** an independent retrain from those reproduces bundles matching the deployed hashes (or
  equivalent eval behavior within a predeclared tolerance).
