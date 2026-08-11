# GAL BINARY HANDOFF — FINAL INTAKE REPORT

Package: `GAL_DEPLOYED_BINARY_HANDOFF.zip`
- absolute path: `/home/nada/PycharmProjects/ArchiTexture/GAL_DEPLOYED_BINARY_HANDOFF.zip`
- size: 3,984,332,117 B · sha256 `ac2313c0ec1d37c8cdbb0dcbdbc87d1b54aec10f611fbb36764f87bd25436d9c`
- mtime: 2026-08-11 11:34 · extraction: `unzip` → `external/gal_binary_handoff_working/` (env tarball extracted separately)
- extracted: 12,092 files / 533 MB (excl. 3.46 GB env tarball) + env unpacked to `external/gal_env/`

## Integrity gate — **PROVEN**
`sha256sum -c HASHES.sha256` (12,092 lines): **12,091 OK, 0 FAILED (mismatch), 0 missing** except the
deliberately-unextracted `environment/openworldsam_reproducer.tar.gz` (itself hash-listed; verified in
place). No corrupted files, no zero-byte anomalies, no broken links.

## Binary identity vs documented deployed hashes — **ALL MATCH**
| asset | path | sha256 | matches doc? |
|---|---|---|---|
| PTD encoder | `encoder/ptd_encoder_swinb_pre_ring.pt` | `b0247179…dde3c` | ✅ |
| Stage-A learned bundle | `encoder/ptd_learned_swinb_pre_ring.pkl` | `a7cbaf62…0aed` | ✅ |
| v3 grouping bundle | `bundles/v3/…sanitized.pkl` | `39a0421f…082c` | ✅ (SOURCE_ASSETS) |
| v4 selector bundle | `bundles/v4/…sanitized.pkl` | `ae7b6cf5…60e1` | ✅ |
| v6 coverage bundle | `bundles/v6/…sanitized.pkl` | `5eae5a3b…0966` | ✅ |
| v8 partition bundle | `bundles/v8/…sanitized_cuda.pkl` | `ae8bfebf…262c` | ✅ |
| acute rescue bundle | `bundles/rescue/…candidate.pkl` | `24855a18…13cd` | ✅ |
| dense proposal bank | `proposal_bank/payload/` (9,740 masks) | content digest `bbee5007…224c` | ✅ (recomputed from manifest) |
| v9 core masks | `v9_masks/masks/` (256) | dir digest `35f9975d…` | ✅ (SOURCE_ASSETS) |
| final predictions | `predictions/masks/` (256) | dir digest `ea916ee1…` | ✅ |

## Contents (top level)
`code/` (deployed `texturesam_v2` + runners), `encoder/`, `bundles/{v3,v4,v6,v8,rescue,gain,safe_switch}`,
`proposal_bank/` (+manifest), `v9_masks/`, `predictions/` (+official exports), `intermediates/trace_448/`,
`evaluation/` (official evals, failure taxonomy, rescue reliability, calibration), `environment/`
(provenance + packed `openworldsam` env), `configs/`, `logs/reproduction_attempt/`, `SOURCE_ASSETS.csv`,
`MANIFEST.csv`, `HASHES.sha256`, `README.md`.

## Original provenance paths (from SOURCE_ASSETS.csv)
All assets are byte-identical copies of `/home/galoren/TextureSAM-v2/{artifacts,reports,data}/…`; the
bank was a symlink farm materialized to portable PNGs. Encoder + Stage-A bundle from
`/home/galoren/TextureSAM-v2/artifacts/`. Env = packed `/home/galoren/anaconda3/envs/openworldsam`.

## Reproduction-env resolution (important)
The packed env, run with `PYTHONNOUSERSITE=1`, reports the **exact deployed stack**: torch
2.5.1+cu121 (CUDA), **sklearn 1.7.2 (matches the pickles)**, timm 0.6.13, numpy 1.26.4. Without that
flag the user-site (`~/.local`) leaks torch 2.11/timm 1.0.22 and breaks the Swin state_dict — so all
reproduction runs MUST set `PYTHONNOUSERSITE=1`.

## Working-copy note (non-mutating to originals)
The v4/v6/v8/rescue **working-copy** pickles had their stored absolute `v3_bundle_path` /
`ptd_*_bundle` / `ptd_checkpoint` **path strings** repointed from `/home/galoren/…` to the handoff
locations (estimator objects unchanged). The original ZIP and `external/gal_binary_handoff_working`
HASHES-verified copies are untouched by this; repath is applied only to the copies used for execution.

## Still missing (confirmed, from handoff `configs/MISSING_ASSETS.md`)
- Stage-A/acute **training scene/pair manifests + seed** — `NEVER FOUND`.
- Literal deployed launch argv + release-local env dump — `NEVER FOUND` (reconstructed cmd = STRONGLY SUPPORTED).
- Exact git commit for the deployment tree — `NEVER FOUND`.
These block *training* provenance only, not inference replay.
