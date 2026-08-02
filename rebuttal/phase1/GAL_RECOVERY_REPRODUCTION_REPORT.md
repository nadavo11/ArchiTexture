# GAL RECOVERY — REPRODUCTION REPORT

Tests whether the package lets **us independently** reproduce the deployed RWTD result. It does not
(binaries withheld), but it fully specifies the chain and is corroborated by Gal's own reruns and by
paper §05. Verified-by-us vs attested-by-Gal is marked throughout.

## Recovered deployed chain (code-derived, verified against `proposal_counts_by_stage.csv`)
```
RWTD image
  → frozen dense proposal bank  (multibank; 256 imgs, 9740 masks, 29–51/img, mean 38.05; digest bbee5007…)
  → Stage-A: hybrid descriptor (1084-D) → learned pair merge (thr 0.44) → component scorer → conservative core C*
  → [core mask root == encoder_stageA_timm_full256/swinb_pre_ring == margin_guard_sweep_swin256/margin_0p0]
  → RWTD acute rescue: for each (C*, R_k) build core-vs-candidate features
        → balanced logreg candidate_cls (keep core unless a candidate is positive)
        → HistGBR predicted gain (pick highest-gain positive candidate)
        → oracle_safe_winner labels; repair_mix training
  → final mask = core on 235/256 images, rescued on 21/256  (final_source ∈ {v9_keep, margin_keep_core, acute_learned_rescue})
  → evaluator: partition-invariant mIoU/ARI (family A)
```
This is **the same architecture the manuscript describes** (paper §05: frozen bank; learned pair +
component core; RWTD-only dense-rescue switch). The strict `v4/v6/v7/v8/v9` chain is **retained but
NOT the deployed core** — Gal: `strict_ptd_v9_gate` masks match `margin_0p0` on only 112/256.

Per-stage settings (verified from shipped metrics JSONs): see INTAKE §5.

## Decision gates
| Gate | Definition | Status | Basis |
|---|---|---|---|
| **A — exact inference recovered** | *we* regenerate Gal's final predictions + aggregate metrics | **BLOCKED (cannot execute)** | weights, bank masks, prediction masks all withheld. Gal attests byte-identical `smoke448` + `smoke10`; we cannot independently replay. |
| **B — exact training recipe recovered** | all training assets/manifests/targets/hyperparams exist | **FAIL (partial)** | hyperparameters, thresholds, feature-line captures, sample counts recovered; **scene/pair manifests NEVER FOUND** for both 480-sample Stage-A and 256-sample acute. |
| **C — independent retraining succeeds** | retrain → equivalent models under tolerance | **FAIL (cannot attempt)** | depends on B (manifests) + encoder weight. |
| **D — clean packaging (no Gal-specific abs paths)** | clean env runs recovered method | **PARTIAL** | code + configs sanitized (`<HOME>` placeholders, `PATH_MAP_SANITIZED.csv`); env lock present; but load-bearing binaries excluded → not runnable as shipped. |
| **E — paper claim supportable** | manuscript describes what the system does | **PASS / STRENGTHENED** | recovered chain + counts (480 / 256) + `candidate_cls` + `oracle_safe_winner` match paper §05 verbatim; evaluator family now pinned (0.7642 mIoU, family A). |

## What we CAN state as verified (from in-hand, hash-matched files)
1. Package integrity (55/55).
2. Exact deployed hyperparameters/thresholds for Stage-A, acute, v4/v6/v8.
3. The deployed chain structure and the per-image `final_source` distribution (21 rescued / 256).
4. The evaluator-family resolution (see parity report).
5. The acute runner source code (hash `2b27ccfd…`) and its true import graph.
6. Consistency of all of the above with the manuscript.

## What we CANNOT state as verified (attested by Gal only, or missing)
1. That executing the pipeline yields 0.7642 / byte-identical masks — **not independently reproduced** (no binaries).
2. Exact training-data reconstruction — manifests missing.
3. The literal launch argv / interpreter — reconstructed, STRONGLY SUPPORTED.

## Path to close Gate A
Request from Gal the **exact, hash-named binaries** already fingerprinted in this package (see
`GAL_RECOVERY_FINAL_VERDICT.md` §"Request list"). On receipt, `sha256` them against Gal's supplied
values and run the recovered acute runner on ≥10 predeclared RWTD ids — converting Gate A from
BLOCKED to (expected) PASS without any retraining.
