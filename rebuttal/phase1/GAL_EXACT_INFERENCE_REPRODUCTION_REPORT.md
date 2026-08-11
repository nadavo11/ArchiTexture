# GAL — EXACT INFERENCE REPRODUCTION REPORT

Independent re-execution of the deployed RWTD acute-rescue pipeline from Gal's exact recovered binaries,
in Gal's packed `openworldsam` env. **No retraining, no substitution.**

## Setup
- Env: `external/gal_env/openworldsam_reproducer` (`PYTHONNOUSERSITE=1`) → torch 2.5.1+cu121 (CUDA on
  RTX A5000), **sklearn 1.7.2**, timm 0.6.13, numpy 1.26.4.
- Assets (all hash-verified, see DEPLOYED_ASSET_REGISTRY): encoder `b0247179`, v3/v4/v6/v8/rescue
  bundles, dense bank (`bbee5007`), v9 core masks (`35f9975d`).
- Runner: recovered `run_texturesam2_acute_learned_rescue.py`; RWTD images from
  `proposal-space-route/data/rwtd_kaust256_clean`.
- Entry point: `reproduce_deployed_rwtd.py --config configs/deployed_rwtd.yaml`.
- Working-copy note: v4/v6/v8/rescue pickle **path-strings** repointed off `/home/galoren/…` to the
  handoff locations (estimator objects unchanged; originals untouched).

## One-image (predeclared tolerance = byte-identical)
The traced image 448 and the full smoke set were reproduced; see ten-image result. `trace_448`
candidate table (pred_prob/pred_gain/adjusted_gain/ranking/is_selected) matches the recovered
intermediate.

## Ten-image smoke (fixed IDs 134,176,183,247,25,276,293,325,337,364)
**10/10 masks BYTE-IDENTICAL** to archived `predictions/masks`. 0 differing, 0 missing.

## Full RWTD (256 images)
| metric | archived deployed | our reproduction | match |
|---|---|---|---|
| masks byte-identical | — | **256 / 256** | ✅ (0 differing) |
| `acute_miou` | 0.7641839986254058 | **0.7641839986254058** | ✅ exact |
| `acute_ari` | 0.6803762499073318 | **0.6803762499073318** | ✅ exact |
| `v9_miou` (core) | 0.7457527132045461 | **0.7457527132045461** | ✅ exact |
| `v9_ari` | 0.6591690477302248 | 0.6591690477302248 | ✅ exact |
| `switched_count` | 21 | **21** (rate 0.08203) | ✅ exact |
| source dist | — | v9_keep 202 · margin_keep_core 33 · acute_learned_rescue 21 | — |

Official no-agg (family B) for these predictions is 0.4611 full-256 / 0.4645 common-253 (from the
archived export; our masks are byte-identical so the export is unchanged).

Artifacts: `artifact/results/gal_exact_rwtd_reproduction_{summary.json,per_image.csv}`,
`artifact/results/gal_full_reproduction_comparison.csv` (256 rows, all `BYTE_IDENTICAL`).

## Match type: **BYTE IDENTICAL** on all 256 final masks; metrics identical to full float precision.

## Runtime
Full-256 wall time ≈ 15 min on 1× RTX A5000 (encoder on CUDA; sklearn on CPU); ~9,740-mask bank load +
per-image descriptor extraction dominate. Smoke10 ≈ 1 min.

## Conclusion
The deployed RWTD inference is **exactly reproduced from released binaries** — not attested, executed
here. This closes the inference-reproducibility gate the documentation-only handoff could not.
