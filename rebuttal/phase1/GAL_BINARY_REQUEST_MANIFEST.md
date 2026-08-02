# GAL — DEFINITIVE BINARY-REQUEST MANIFEST

Purpose: hand Gal an exact, hash-checkable list of the binaries needed to make the deployed inference
**executable on our side**, requesting **only genuinely missing files** (each candidate was compared
against local disk by SHA-256; matches are excluded). Machine-readable twin:
`artifact/recovered_deployed_pipeline/BINARY_REQUEST_MANIFEST.csv`.

**No retrain / no approximate / no regenerate / no substitute.** Local reconstructions that do not
hash-match the deployed value are treated as ABSENT, not as usable stand-ins.

## Already present locally — DO NOT REQUEST
| asset | filename | expected sha256 | local status |
|---|---|---|---|
| PTD Swin-B encoder | `ptd_encoder_swinb_pre_ring.pt` (350,895,406 B) | `b0247179…dde3c` | **PRESENT + hash MATCH** at `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/artifacts/` |
| Final acute prediction masks | `…/texturesam2_acute_learned_rescue/masks/` (256 files) | per-file manifest not supplied; run_summary `82653c2c…` | **PRESENT** (archived outputs → Gate-A comparison target). Ask Gal for per-file hashes to verify. |

## REQUEST — genuinely missing (blocks executable inference)
| # | filename | sha256 | size | stage | loader call | linked result |
|---|---|---|---|---|---|---|
| B1 | `ptd_learned_swinb_pre_ring.pkl` | `a7cbaf62…0aed` | 130,928,525 B | Stage-A learned pair+component **core** | `PTDLearnedMergeScorer(bundle)` (via `build_learned_single_selector` / Consolidator, feature_version prefix) | core `v9_miou=0.7458` |
| B2 | `ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl` | `24855a18…13cd` | 912,474 B | RWTD acute `candidate_cls` dense-rescue | `pickle.load(bundle_path)` in `run_texturesam2_acute_learned_rescue._load_or_train_bundle` | final `acute_miou=0.7642` |
| B3 | `ptd_v4_set_bundle_sanitized.pkl` | `ae7b6cf5…60e1` | — | core surrogate v9stack (selector) | `PTDV4SetScorer(args.ptd_v4_bundle)` | core C* (thr 0.30) |
| B4 | `ptd_v6_coverage_bundle_sanitized.pkl` | `5eae5a3b…0966` | — | core surrogate v9stack (coverage) | `PTDV6CoverageScorer(args.ptd_v6_bundle)` | core C* (thr 0.35) |
| B5 | `ptd_v8_partition_bundle_sanitized_cuda.pkl` | `ae8bfebf…262c` | — | acute core surrogate (v8 partition) | `PTDV8PartitionScorer(args.ptd_v8_bundle)` | acute rescue features |
| B6 | dense multibank `strict_ptd_v11_multibank/overnight_multibank_promptstyle_fixed/` | content digest `bbee5007…224c` | 256 imgs / 9740 masks | frozen proposal **bank** (input) | `PromptMaskProposalStore(ProposalLoadConfig(root=--dense-prompt-masks-root))` | all downstream |
| B7 | deployed core masks `margin_guard_sweep_swin256/margin_0p0/masks/` (≡ `swinb_pre_ring/masks`) | core summary `18be17ac…` | 256 masks | Stage-A core consumed by acute runner (`--v9-masks-root`) | PNG read | core `v9_miou=0.7458` |

B7 note: **request OR regenerate.** If Gal ships B1 + B6 + (already-have) encoder, we can regenerate
the core masks ourselves via the Stage-A path; requesting them directly is the faster verification
shortcut. Either is acceptable — no substitution of non-matching masks.

Local reconstructions that were checked and **rejected** (hash-mismatch, not substituted):
`results/canonical_method_rerun_2026_07_24/artifacts/ptd_v4_set_bundle_{full,matched,smoke,swinb_matched}.pkl`
and the analogous v6/v8 files — none match `ae7b6cf5 / 5eae5a3b / ae8bfebf`.

## REQUEST — training gate only (separate from executable inference)
| OPT1 | acute (256) + Stage-A (480) synthetic scene/pair **manifests + training seed** | `NEVER FOUND` | needed only to raise training reproducibility T3→T2 (Q4). |

## Arrival protocol (run in order; stop on first failure)
1. **Verify hashes.** `sha256sum` every received file against the values above (B6 via its content-manifest digest). Any mismatch → reject, do not proceed.
2. **Safely inspect serialization.** Load each `.pkl` in an isolated/disposable environment; record fully-qualified estimator class, input dim, ordered feature names, hyperparameters, thresholds — cross-check against the recovered `*_metrics.json`. No arbitrary-pickle execution in the main env.
3. **One traced image.** Run the recovered acute runner on a single RWTD id with full stage tracing; compare each stage to the archived artifact under a **pre-declared** tolerance.
4. **Fixed ten-image smoke.** Ten predeclared RWTD ids (low/median/high proposal count; rescued + non-rescued). Gate: all execute, no silent fallback, no missing bundle, no manual path patch; outputs match archived under the declared criterion.
5. **Full RWTD reproduction.** Full set with the received bank + bundles + encoder + evaluator; compare to the 256 archived final masks (HAVE2) and to `acute_miou=0.7642` / official `overall_average_iou=0.4611` (full-256).
6. **Then, separately, assess training reproducibility** (only after inference passes; needs OPT1).

On step 5 passing → verdict advances from *EXECUTABLE INFERENCE BLOCKED* to *EXACT INFERENCE RECOVERED*, and checklist #1 can be reconsidered for an unqualified Yes.
