# FPN ablation packaging — integrity report

**FPN RESULT PACKAGE PAPER-READY: YES**

| Question | Answer |
| --- | --- |
| Numbers changed | **NO** |
| Predictions changed | **NO** |
| Any experiment rerun | **NO** |
| Manuscript touched | **NO** |

Packaging only. No model was loaded, no feature was extracted, no clustering was run, and
no metric was recomputed from images. Every aggregate in the bundle was re-derived from
the retained per-image CSVs and checked against the retained summary before anything was
written.

- Science closed at commit `cd24e6553469d56343363539b95a68ced082e0d0`
- Packaged at `2026-08-14T13:35:17Z`
- Bundle: `artifact/results/fpn_ablation/` — 20 files, 1,764,817 bytes (19 hashed + manifest)

---

## Commands run

```bash
# 1. non-destructive verification of the retained artifacts
python scripts/feature_clustering/run_fpn_level_ablation.py --verify-existing

# 2. build the bundle (integrity-gated; aborts on any drift)
python scripts/feature_clustering/package_fpn_ablation.py
```

Both exited 0. No other command touched `results/` or `paper/`.

---

## Verification outcome

`--verify-existing` — **VERIFICATION PASSED**, 0 failures across 28 checks. It loads no
images and no model weights.

| Group | Result |
| --- | --- |
| Pyramid inventory | `fpn_0`=[32,256,256], `fpn_1`=[64,128,128], `fpn_2`=[256,64,64]; `fpn_2` bit-exactly `image_embed`; shapes consistent across probe images and stable across all 253; repeat forward pass bit-exact |
| Image count | 253 for each of the 11 arms |
| Aggregates | all 11 arms recomputed from per-image files, all match the retained summary to < 1e-12 |
| Locked primary | aggregate 0.890140 / 0.809959; population matches; **per-image exact equality** to `results/feature_protocol_recovery/native_grid_per_image.csv` |
| A2 ≡ B2 | `max\|A2−B2\| = 0.0` exactly |
| Prediction hashes | all **2,783** stored label maps match their recorded SHA-256 |
| Primary-arm purity | primary arm clusters the raw native feature directly; pooling confined to the separate pooled arm; ablation runner references no pooling/median/flip operation (AST identifier scan); no scipy filtering import; Experiment D recorded NOT APPLICABLE |

The packaging script re-applies four independent integrity gates before writing (pyramid
match, aggregate recomputation, primary value + per-image equality, `max|A2−B2| = 0`) and
aborts on any drift. None fired.

### Note on the purity checks

Three purity checks failed on first implementation and were **fixed in the checking code,
not in the science**: two scanned for substrings that appeared in their own failure
messages, and one flagged `_pool(native_feature)` — which legitimately produces the
separate, separately-reported pooled arm and never feeds the native arm. They were
replaced with an AST identifier scan, which cannot be triggered or masked by docstrings,
comments, or message strings. No result was touched.

---

## Files packed

All under `artifact/results/fpn_ablation/`. SHA-256 truncated to 16 hex chars here; full
digests in `FPN_ABLATION_MANIFEST.json`.

### A. Machine-readable summaries

| File | SHA-256 |
| --- | --- |
| `fpn_inventory.json` | `31937d203b6e565b` |
| `single_native_summary.csv` | `277febd649ee7d10` |
| `single_matched64_summary.csv` | `40014f240bf76435` |
| `concat_summary.csv` | `eacb955a678e7db0` |
| `late_consensus_summary.csv` | `3a13718cecbb9d7b` |
| `paired_statistics.csv` | `1eb84847e9224c9c` |
| `help_hurt_counts.csv` | `b448bdf95a668bc5` |

### B. Per-image results (253 rows per arm)

| File | SHA-256 |
| --- | --- |
| `single_native_per_image.csv` | `9f4deddea03bfb6f` |
| `single_matched64_per_image.csv` | `20308b7a2b9582ec` |
| `concat_per_image.csv` | `9b718831e1c593c7` |
| `late_consensus_per_image.csv` | `050c984d6e85a738` |

Schema — every row carries: `image_id`, `arm`, `miou`, `ari`, `source_grid`,
`source_levels`, `target_grid` (empty when unresized), `resized` (`no`/`yes`/`no-op`),
`cluster_grid`, `feature_channels`, `assignment`, `prediction_hash_sha256`.

The `source_grid`/`target_grid` columns are new in the packaged copies — a deterministic
relabelling derived from each arm's definition, not a recomputation. Metric values are
copied verbatim from the retained files.

### C. Paper tables and provenance

| File | SHA-256 |
| --- | --- |
| `paper_fpn_ablation_table.csv` | `0632d8c2ec21277b` |
| `paper_fpn_fusion_table.csv` | `48e9421daf00e091` |
| `FPN_ABLATION_MANIFEST.json` | (cannot hash itself) |
| `ablation_summary.json` | `d226c25e93d69c00` |
| `README.md` | `06f8d1fa5508d754` |
| `resolution_control_summary.md` | `063f7d82ccf3981e` |

### D. Qualitative

| File | SHA-256 |
| --- | --- |
| `fpn_ablation_qualitative_panel.png` | `77adbd95fecf4a0e` |
| `fpn_ablation_qualitative_panel.pdf` | `3b02023a358fb35e` |
| `qualitative_manifest.json` | `75adf2dba9ce1d00` |

Counterexample preserved: case B is image **319**, where `fpn_0` (0.904) beats `fpn_2`
(0.531) by 0.373 mIoU. Cases are selected by deterministic argmax/argmin over matched-64
per-image mIoU, recorded in `qualitative_manifest.json`.

**PDF caveat:** the panel is raster-embedded, not vector. The visualization code is
PIL-based and composites pixel overlays onto photographic inputs, so no true vector
rendering is available. This is recorded in the manifest as `qualitative_pdf_note` rather
than presented as a vector figure.

---

## Provenance recorded in `FPN_ABLATION_MANIFEST.json`

Git commit (science + packaging), model `facebook/sam2.1-hiera-small`, HF snapshot
`ee5bba1d82bb8749febdf90f45e84b687142ba03`, checkpoint SHA-256
`6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38`, adapter class and
module path, image manifest path + SHA-256
`cbeecc142904a3de88806d03d71b9bce35b7f6efdcc59c010cfcbd1db251d68f` (253 IDs), canonical
primary runner + its artifact SHA-256
`99397fad1f86a9e4217dbea50ee5601db661bdb985eb58b651e11286640e5345`, ablation runner,
evaluator implementation, clustering implementation, bootstrap implementation, seed
information, UTC timestamp, environment versions (Python 3.10.12, torch 2.7.0+cu118,
numpy 1.26.4, Pillow 12.1.1, RTX A5000), and per-file SHA-256 for all 19 packaged files.

The measured pyramid is recorded by **exact key and shape**, with `fpn_2 == image_embed`
flagged bit-exact. It is not relabelled fine/mid/coarse anywhere in the bundle.

---

## Registry

One row added to `results/EXPERIMENT_LEDGER.md` as **R16** (`completed` / `ablation` /
headline `no`), linking runner, verification and packaging commands, manifest source,
summary tables, qualitative figure, report, and the closing commit.

`results/EXPERIMENT_LEDGER.md` is the experiment registry; it is not part of the
manuscript. No file under `paper/` was read or written.

---

## Result values in the bundle (unchanged from `cd24e655`)

| Level | Native | Matched-64 |
| --- | ---: | ---: |
| `fpn_0` | 0.477553 / 0.155221 | 0.571917 / 0.290754 |
| `fpn_1` | 0.564130 / 0.273711 | 0.677250 / 0.447681 |
| `fpn_2` | 0.890140 / 0.809959 | 0.890140 / 0.809959 |

Fusion: C01 0.680030, C02 0.798460, **C12 0.879622**, C012 0.825654, E012 0.804040.
Best fusion C12 vs `fpn_2`: ΔmIoU −0.010518, 95% CI [−0.026405, +0.005306], 92 helped /
161 hurt / 0 tied — not a supported improvement. Experiment D: NOT APPLICABLE (channel
dims 32/64/256).

Verdict from the science report is unchanged: **`FPN_2 CLEARLY BEST`**.
