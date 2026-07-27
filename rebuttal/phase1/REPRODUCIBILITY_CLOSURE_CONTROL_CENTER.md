# REPRODUCIBILITY CLOSURE — CONTROL CENTER

Branch: `reproducibility-closure` (from `79f37fac`) · Date: 2026-07-27
Statuses: **VERIFIED / REBUILT / RERUN / BLOCKED / FAILED / PAPER-READY**

## PATH B EXECUTION LOG (canonical reproducible pipeline)
Decision: **Path B** (deployed bank/bundles unrecoverable on both machines). Config predeclared in
`configs/wacv_canonical_proposal_pipeline.yaml`. Compute: H100 NVL 96 GB (hpc-node13).

| Stage | Status | Detail |
|---|---|---|
| H100 env (uv py3.11 + torch 2.5.1+cu121 + SAM2 + timm 0.6.13) | **DONE** | CUDA verified; encoder loads |
| Code + encoder + PTD(4217) transfer to H100 | **DONE** | `~/architexture_repro/{code,artifacts,datasets}` |
| RWTD canonical SAM2 bank (config B_mid, pps32/iou0.80/stab0.90/min100) | **REBUILT (running→done)** | `~/architexture_repro/banks/rwtd_canonical_v1`, ~46 masks/img |
| Learner training pipeline validated | **VERIFIED** | smoke: pair val AUC 0.998 / F1 0.989, comp MAE 0.122 (51s) |
| v3 pair/merge + component-score, 3 seeds (1337/38/39) | **RERUN (running)** | `~/architexture_repro/bundles/v3_seed*.pkl` |
| Canonical method scope | **DECIDED** | grouping + selector, **NO repair** (user 2026-07-27); v6/v8/rescue excluded |
| RWTD canonical inference + eval | **BLOCKED (debug)** | consolidator init/first-image hangs on H100 (encoder not on GPU, 0 MiB; CPU-bound / init stall). Script `scripts/campaign/canonical_infer_eval.py`. Needs device fix (force encoder.to(cuda)) + init-hang diagnosis. Bundles v3_seed{1337,1338,1339}.pkl ready; bank ready. |
| baselines / diagnostics / stats / top-k / failure audit | pending | next |
| STLD canonicalization | pending | R4 |
| paper-number replacement + internal comparison | pending | after reruns |

Key unlock: PTD learner training is **self-contained** — it composites synthetic multi-texture
scenes from the PTD texture library (voronoi) and fragments them into training proposals with known
grouping GT; it does NOT require the (missing) PTD proposal bank. Only `ptd_root` + encoder needed.


> **STAGE-0 REALITY CHECK (raised immediately, per mandate §15).** Two core premises of the
> campaign do not hold on this machine and are reported before any compute is spent:
> 1. **No H100 infrastructure exists here.** GPU inventory = **1× NVIDIA RTX A5000 (24 GB)**. Host
>    RAM = 31 GB total with **~2.2 GB available** (26 GB already in use). Storage = 220 GB free.
>    A full from-raw retrain + supervision-scaling + clean-machine pipeline is not feasible on this
>    node; it needs the external H100 environment the mandate assumes but that is not attached here.
> 2. **The deployed proposal bank cannot be rebuilt to a *deployed-exact* state from retained files**
>    (evidence below). A *faithful SAM2 reconstruction* is possible; a bit-exact reproduction is not.

## Environment inventory
| item | value |
|---|---|
| start commit | `79f37fac` |
| branch | `reproducibility-closure` |
| GPU | 1× RTX A5000, 24 GB (no H100) |
| CPU / RAM | 24 cores / 31 GB total, ~2.2 GB available |
| storage | 220 GB free |
| torch | 2.7.0+cu126, CUDA available, 1 device |
| SAM2 weights | `facebook/sam2.1-hiera-large` + `-small` in HF cache (usable) |
| RWTD raw images | `datasets/RWTD` (present) |
| PTD scenes | `datasets/ptd/extracted/ptd` (4219 files, present) |

## Recoveries made this stage (genuine, evidence-backed)
| Artifact | Status | Evidence |
|---|---|---|
| PTD encoder `ptd_encoder_swinb_pre_ring.pt` | **VERIFIED (recovered)** | on disk, 350,895,406 B, **sha256 = b0247179…dde3c matches** `canonical_method.yaml` |
| DTD cnn `dtd_small_cnn.pt`, `ptd_convnext_tiny.pt` | present | in `proposal-space-route/artifacts/` |
| Reconstructed learned bundles v3/v4/v6/v8 | present | `results/canonical_method_rerun_2026_07_24/artifacts/*_swinb_matched.pkl` (v3/v4 faithful; v6/v8 diverge) |
| Surviving SAM2-original RWTD bank | present | `…/sam2_original_baselines_20260313/rwtd/masks` = **9,751 masks / 256 imgs** |
| Surviving per-prompt masks | present | 7,858 `rwtd_<id>_p00_m00X.png` under `repro_upstream_eval/official_0p3_promptstyle` |
| Merge tool | present | `scripts/build_promptstyle_multibank.py` (merges source roots; does **not** run SAM) |

## Gate scorecard
| Gate | Status | Grounded finding |
|---|---|---|
| **R1 proposal bank** | **BLOCKED for deployed-exact; REBUILDABLE as reconstruction** | See "R1 evidence" below |
| **R2 learned methods** | **BLOCKED (retrain-from-scratch); PARTIAL (recovered)** | encoder recovered + reconstructed bundles present, but PTD **training** bank empty → cannot retrain from raw; MIQ-01/04/07 deployed bundles still off-disk |
| **R3 main results (from raw)** | **BLOCKED** | depends on R1/R2; feature-route Table 1 IS reproducible from raw (no bank needed), proposal-route is not deployed-exact |
| **R4 STLD canonical** | **IN PROGRESS** | learned method covers all 200; TextureSAM/sam2-original cover ~199; "common-182" = both-valid intersection. Canonical all-200 needs TextureSAM valid on all 200 (under investigation) |
| **R5 statistics/scaling** | **BLOCKED** | supervision scaling needs the PTD training bank (empty) + exact AMG config (unrecorded); seed variance needs retrain |
| **R6 artifact (fast+full)** | **PARTIAL** | fast reproduction (Level A) already PASS 18/18; full raw-input (Level B) blocked on R1 for the proposal route |
| **R7 documentation** | **ACHIEVABLE** | experiment registry + compute records can be produced for everything that runs |
| **R8 checklist** | **NOT MET** | per mandate §12, do not flip to "Yes" until gates pass; see CHECKLIST_YES_EVIDENCE.md |

## R1 evidence (why deployed-exact is Blocked)
- `canonical_method.yaml` records: `sam_checkpoint: UNKNOWN — no SAM/SAM2 weight file found in
  checkout`; `SAM extraction inputs absent`; `recovered: false — LOAD-BEARING checkpoint missing`.
- The AMG hyperparameters (points_per_side, pred_iou_thresh, stability, crop_n_layers, NMS) appear
  in **zero** retained configs.
- Deployed bank dir `strict_ptd_v11_multibank/overnight_multibank_promptstyle_fixed/` = **empty**.
- **Aggregate match, per-image mismatch:** the retained oracle per-image `proposal_count` totals
  9,740 (mean 38.05) with a **bimodal 29–51 distribution** (modes at 36 and ~50). The surviving
  sam2_original bank totals 9,751 (mean 38.09) — same aggregate yield to 0.1%, so the **SAM2 AMG
  yield is reproducible** — but its per-image spread is wide (6–53) and matches the oracle exactly
  on only 3/256 images. The deployed multibank applied a merge+dedupe+per-image normalization whose
  source roots and parameters are **unrecorded**; that specific 29–51 shape is not reconstructable
  from retained files.
- **Conclusion:** a faithful SAM2 bank can be rebuilt (from cached SAM2.1 or the surviving
  sam2_original masks) and reproduces aggregate yield, but it is **not** byte/where-for-where the
  deployed bank. Presenting it as deployed would violate the standing integrity rule. → remains a
  documented reconstruction; deployed-exact requires author artifacts (merged source roots or the
  bank archive + merge/cap parameters) = MIQ-02.

## What is achievable without the missing assets (candidate work, pending user steer)
- **Feature-route Level-B reproduction** (Table 1) fully from raw — needs no bank; SAM2/DINO/CLIP cached.
- **Faithful SAM2 bank rebuild** + downstream oracle/diagnostic reruns, reported as
  reconstruction-vs-retained *with documented differences* (not deployed-exact).
- **Encoder + reconstructed-bundle documentation** (MIQ-06 encoder now closed).
- **STLD canonicalization investigation** toward one all-200 comparison.
- **Experiment registry + compute records** for everything that runs.

## What is NOT achievable on this node / from these files
- Deployed-exact proposal bank (MIQ-02) → deployed-exact main-table reproduction.
- From-scratch learner retrain + 3-seed supervision scaling (empty PTD training bank + unrecorded AMG config).
- H100 clean-machine full-pipeline run (no H100 attached; 2 GB free host RAM).

## Immediate blocker summary (mandate §15)
1. proposal bank: **deployed-exact = BLOCKED (MIQ-02)**; reconstruction feasible.
2. learner reconstruction: encoder **recovered**; deployed bundles **BLOCKED (MIQ-01/04/07)**; retrain-from-scratch **BLOCKED (empty PTD bank)**.
3. supervision scaling: **BLOCKED** (same root).
4. top-k: **BLOCKED** for the deployed selector; computable only on a reconstruction.
5. STLD population: **IN PROGRESS** (all-200 feasible iff TextureSAM valid on 200).
6. full reproduction: feature-route feasible; proposal-route **BLOCKED**.
7. infrastructure: **no H100; single 24 GB GPU; ~2 GB free RAM.**
