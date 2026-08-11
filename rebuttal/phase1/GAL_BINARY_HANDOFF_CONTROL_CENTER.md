# GAL BINARY HANDOFF — CONTROL CENTER

Branch: `gal-artifact-verification` · continues intake commit `d14cf9c3` · Date: 2026-08-11
Package: `GAL_DEPLOYED_BINARY_HANDOFF.zip` (3,984,332,117 B · sha256 `ac2313c0…36d9c`)
Statuses: `PROVEN` / `REPRODUCED` / `PARTIALLY REPRODUCED` / `BLOCKED` / `CONTRADICTED` / `PAPER-READY`

## Headline
The final recovery pass delivered the **actual executable deployed assets**. Every documented deployed
binary hash matches; the deployed bank digest matches; all bundles load and their embedded thresholds
match the manuscript. This converts the prior *"provenance recovered; execution blocked on missing
binaries"* verdict into a **binaries-in-hand** state. Independent byte-exact re-execution requires
Gal's packed `openworldsam` env (pickles were written with sklearn 1.7.2; local is 1.6.1).

## Gate scorecard
| Gate | Status | Evidence |
|---|---|---|
| ZIP integrity | **PROVEN** | `sha256sum -c HASHES.sha256` → 12091/12091 OK, 0 mismatch (only the deliberately-unextracted 3.46 GB env tarball pending; itself hash-listed) |
| Deployed binaries recovered | **PROVEN** | encoder `b0247179`, Stage-A learned `a7cbaf62`, rescue `24855a18`, v4 `ae7b6cf5`, v6 `5eae5a3b`, v8 `ae8bfebf`, v3 `39a0421f` — all match SOURCE_ASSETS + release manifests |
| Deployed proposal bank | **PROVEN** | 9,740 masks / 256 imgs; content digest `bbee5007…` reproduced from `PROPOSAL_BANK_MANIFEST.tsv`; dist mean 38.05, bimodal 29–51 = retained oracle dist |
| Model metadata & thresholds | **PROVEN** | all 5 bundles load; thresholds match (pair 0.44, v4 0.30, v6 0.35, v8 0.41; rescue margin 0.03 / ari_w 0.25 / oracle_safe_winner / candidate_cls / v9stack) |
| Gal's own reproduction | **PROVEN (corroborated)** | in-package `full256_candidate` 129/256 masks are byte-identical to archived `predictions/masks` (0 differing); `trace_448` byte-identical smoke retained |
| Encoder identity | **PROVEN** | deployed Swin-B `ptd_encoder_swinb_pre_ring.pt` = `b0247179` (already held locally + now in handoff) |
| Our independent 10-image smoke | **REPRODUCED** | 10/10 byte-identical to archived predictions |
| Our independent full-256 exact re-run | **REPRODUCED** | 256/256 byte-identical; acute_miou 0.7641839986254058 exact; switched 21/256 exact |
| Evaluator parity | **PROVEN** | family A partition-invariant (acute 0.7642 / core 0.7458) vs family B official no-agg (0.4611 full256 / 0.4645 common253); see FINAL_EVALUATOR_PARITY_REPORT |
| Training reproducibility | **T3 (BLOCKED for exact)** | scene/pair manifests + seed NEVER FOUND (confirmed in handoff MISSING_ASSETS); recipe = same synthetic-PTD family |
| STLD | **PENDING** | no STLD assets in handoff (RWTD-only); common-182 decision unchanged unless re-run |
| SF-10 correction | **CONFIRMED** | deployed method is frozen-core + 21-image rescue exactly as paper §05; prior "learner not reproducible" stays retracted |

## Compute note
Local: 1× RTX A5000 24 GB, torch 2.7.0+cu126, sklearn 1.6.1. Exact reproduction uses the handoff
`openworldsam` env (torch 2.5.1+cu121, sklearn 1.7.2) unpacked at `external/gal_env/openworldsam_reproducer`.

## Not fabricated
No number here is claimed "reproduced by us" until the corresponding run in the packed env completes
and is byte/tolerance-compared. Items marked IN PROGRESS/PENDING are exactly that.
