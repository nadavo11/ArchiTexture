# GAL RECOVERY — INTAKE REPORT

Branch: `gal-artifact-verification` (from `1b059691`) · Intake date: 2026-08-02
Package: `GAL_MACHINE_RECOVERY_SANITIZED.zip`

## 1. Transfer & quarantine
| field | value |
|---|---|
| transfer source | `/home/nada/Downloads/GAL_MACHINE_RECOVERY_SANITIZED.zip` |
| package build time (zip mtime) | 2026-07-28 21:28 |
| download mtime | 2026-08-02 16:52 |
| package size (zip) | 269,314 B |
| extracted size | 4.0 MB |
| file count | 57 files (56 payload + our `LOCAL_VERIFIED_HASHES.sha256`) |
| original dir name | `GAL_MACHINE_RECOVERY_SANITIZED/` |
| symlinks | 0 (Gal `FINAL_VALIDATION`: `symlinks_found: 0`) |
| read-only intake | `external/gal_recovery_original/` (`chmod -R a-w`) |
| working copy | `external/gal_recovery_working/` (all execution/inspection here) |

## 2. Integrity gate — **PASS**
Local inventory: `sha256sum` over every payload file, compared to Gal's `SANITIZED_HASHES.sha256`.

| result | count | detail |
|---|---|---|
| matched (payload) | **55 / 55** | byte-for-byte |
| missing from package | 0 | — |
| extra (local) | 1 | our own `LOCAL_VERIFIED_HASHES.sha256` (expected) |
| hash mismatch | 1 (cosmetic) | `SANITIZED_PACKAGE_MANIFEST.csv`: Gal-listed hash = `e3b0c442…b855` (the sha256 of a **zero-byte file**) → Gal hashed the manifest before writing it; our copy has content. Bookkeeping self-reference, **not** payload corruption. |
| broken symlinks / unreadable archives | 0 | — |

**Integrity conclusion:** every substantive file is authentic to Gal's manifest.

## 3. What the package IS — and IS NOT
This is a **SANITIZED, documentation + metrics package**. By file type: 23 `json`, 9 `py`, 9 `md`, 6 `csv`, 4 `sh`, 2 `yml`, 2 `txt`, 2 `sha256`, 1 `tsv`.

**Zero runnable binaries were shipped** — `find` for `*.pkl *.pt *.pth *.png *.npy *.safetensors` returns nothing. Per `SANITIZED_README.md`, Gal deliberately excluded "raw image/data/model assets and other files with uncertain redistribution status" and kept them **local-only / quarantined, not redistributed**. So the load-bearing weights (`ptd_acute_rescue_*.pkl`, `ptd_v4/v6/v8_*.pkl`, `ptd_encoder_swinb_pre_ring.pt`), the proposal bank masks, and the prediction masks are **named + hash-identified but not present**.

## 4. Component inventory matrix
Linkage labels: `PROVEN` / `STRONGLY SUPPORTED` / `POSSIBLE` / `UNLINKED` / `MISSING`.
"Returned" = present as a runnable/loadable asset in THIS package (not merely described).

| Component | Returned (binary) | Hash-linked | Linked to deployed run | Runnable here |
|---|---|---|---|---|
| Exact code revision (git SHA) | no | n/a | UNLINKED (tree not a git repo) | n/a |
| Acute runner `run_texturesam2_acute_learned_rescue.py` | **yes (source)** | yes (sha `2b27ccfd…`) | PROVEN | no (needs bundles+bank) |
| RWTD proposal bank (dense multibank) | **no (masks withheld)** | yes (digest `bbee5007…`) | PROVEN (by Gal) | no |
| Proposal-generation config | partial (counts/summary) | POSSIBLE | STRONGLY SUPPORTED | no |
| PTD encoder `ptd_encoder_swinb_pre_ring.pt` | **no (weight withheld)** | yes (sha `a7cbaf62…`* / manifest) | PROVEN | no |
| Stage-A learned bundle `ptd_learned_swinb_pre_ring.pkl` | **no (weight withheld)** | yes | PROVEN | no |
| Pair-compat / group ranker (v3) | metrics only | yes | STRONGLY SUPPORTED | no |
| Single-proposal selector (v4) | metrics only | yes (`ae7b6cf5…`) | PROVEN | no |
| v6 bundle | metrics only | yes (`5eae5a3b…`) | PROVEN | no |
| v8 bundle | metrics only | yes (`ae8bfebf…`) | PROVEN | no |
| Acute rescue bundle `ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl` | **no (weight withheld)** | yes (`24855a18…`) | PROVEN | no |
| Training scenes / pair manifests | **MISSING** (`NEVER FOUND`) | n/a | UNLINKED | no |
| Full inference command (literal argv) | reconstructed | n/a | STRONGLY SUPPORTED | n/a |
| Final prediction masks | **no (withheld)** | yes (summary `82653c2c…`) | PROVEN | n/a |
| Evaluator | **yes (source: `texturesam_v2.metrics`)** | yes | PROVEN | partial |
| Exact environment | yes (`environment_deployed.yml`, lock) | STRONGLY SUPPORTED | STRONGLY SUPPORTED | n/a |

\* the `a7cbaf62…` hash is reported by Gal for the Stage-A learned bundle in `DEPLOYED_PIPELINE_REPORT.md`.

## 5. Recovered hyperparameters (verified from shipped metrics JSONs)
- **Stage-A learned** (`ptd_learned_swinb_pre_ring`): 480 samples, `pair_threshold=0.44`, pair val AUC 0.994, score val MAE 0.103.
- **Acute rescue** (`…repairmix_s256_safe_logreg_candidate`): `candidate_cls`, `label_mode=oracle_safe_winner`, `train_core_mode=repair_mix`, `repair_core_prob=0.85`, `ari_gain_weight=0.25`, `safe_min_ari_gain=0.0`, `oracle_slack=0.01`, 256 samples, 2223 train / 564 val pairs, cls val AUC 0.888, val switch-rate 0.902.
- **v4** selector_threshold 0.30 · **v6** 0.35 (τ_area 0.04, τ_cov 0.08) · **v8** 0.41 (τ_area 0.03, τ_cov 0.08, sep 0.30).

## 6. Missing / never-found (blocks independent replay & retraining)
- Runnable weight binaries + proposal-bank masks + prediction masks (withheld by sanitization — quarantined local-only).
- Training scene/pair manifests for both Stage-A (480) and acute (256): **NEVER FOUND**.
- Literal acute release launch line: **NEVER FOUND** (reconstructed command = STRONGLY SUPPORTED).
- Exact git commit / release-local env dump: **NEVER FOUND / UNLINKED**.

See `GAL_RECOVERY_REPRODUCTION_REPORT.md` (gates), `GAL_EVALUATOR_PARITY_REPORT.md` (metric families),
`GAL_TRAINING_REPRODUCIBILITY_REPORT.md` (T-classification), `GAL_RECOVERY_SCIENTIFIC_DISCREPANCIES.md`
(contradiction with prior SF-10), and `GAL_RECOVERY_FINAL_VERDICT.md`.
