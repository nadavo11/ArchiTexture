# OFFICIAL RWTD RESULTS — UNIFIED EVALUATION

These are the current paper-facing RWTD results.

- All **23 experiments** are scored by `scripts/eval_rwtd_unified.py::score_method`.
- All use the same **253 RWTD images** and the same **506 annotated regions**.
- **Every RWTD mIoU/ARI reported in the current manuscript must come from this package.**
- Older evaluator outputs are retained only for historical and audit purposes in
  `artifact/results/archive_legacy_evaluators/` and **must not be used as current manuscript
  results**.

## Reproduce

```bash
python scripts/eval_rwtd_unified.py --output artifact/results/official_rwtd_unified
```

This scores **saved predictions**. It does not retrain and does not re-run any model, with one
exception noted below. Required assets: the ground-truth label maps, the saved prediction exports
listed in `manifest.json`, and the regenerated feature-probe masks in
`artifact/results/feature_probe_masks/`.

The feature-probe masks are inputs, not outputs. They were regenerated once by
`python scripts/export_feature_probe_masks.py`, which re-runs the same deterministic probe and
requires a GPU and the cached backbones. That step is only needed if the masks are lost; every one
of the 2,024 masks is checksummed in `feature_mask_checksums.json`.

## Contents

| File | What it is |
| --- | --- |
| `README.md` | This file |
| `EVALUATION_DEFINITION.md` | The evaluator, stated once, with entry point and commit |
| `rwtd_all_experiments_unified.csv` | Master table, all 23 experiments, machine-readable |
| `rwtd_all_experiments_unified.md` | Master table, rendered, with experiment IDs |
| `rwtd_all_experiments_unified_per_region.csv` | 506 rows × 23 experiments, per-region scores |
| `rwtd_all_experiments_unified_paired.json` | Paired statistics, machine-readable |
| `paired_statistics.json` | Paired statistics including the shared-493 restriction |
| `PAIRED_STATISTICS.md` | Paired statistics, human-readable, with interpretation |
| `rwtd_253_manifest.txt` | The 253 image IDs, in scoring order |
| `rwtd_population_provenance.md` | Population sources, GT equivalence check, exclusions |
| `gt_region_hashes.json` | SHA-256 of each of the 253 ground-truth label maps |
| `feature_mask_checksums.json` | SHA-256 of all 2,024 regenerated feature masks |
| `manifest.json` | Machine-readable package manifest |
| `SHA256SUMS` | Checksums for every file in this package |
| `LEGACY_TO_OFFICIAL_RECONCILIATION.md` | Every legacy value, classified |
| `rwtd_old_to_unified_reconciliation.md` | Old → unified per-row reconciliation |
| `OFFICIAL_RESULTS_FOR_WRITER.md` | The short sheet the writing agent should use |
| `FPN_UNIFIED_RESULTS.md` | FPN level/fusion results, paired statistics, qualitative panel |
| `fpn_unified_levels_and_fusion.csv` | All 11 FPN arms, six decimals |
| `fpn_unified_paired_statistics.json` | FPN paired comparisons vs `fpn_2` |
| `fpn_unified_per_image.csv` | FPN per-image scores (mean of the image's two region rows) |
| `fpn_unified_meta.json` | Per-image aggregation definition; `fpn_2` native≡matched flag |
| `fpn_unified_qualitative_panel.{pdf,png}` | Panel from unified exports, unified annotations only |
| `fpn_unified_qualitative_manifest.json` | Deterministic case selection; image-319 verdict |
| `FEATURE_CONTROL_PAIRED_STATISTICS.md` | SAM2.1-small vs every feature control |
| `feature_control_paired_statistics.{json,csv}` | The same, machine-readable |
| `PROPOSAL_SOURCE_SWAP_STATUS.md` | Original-bank artifact mapping; SAM2.1-large swap not available |

## Headline numbers

Automatic methods:

| Method | Scored regions | mIoU | ARI |
| --- | ---: | ---: | ---: |
| Learned grouping with safe repair | 506/506 | 0.4935 | 0.6842 |
| Learned grouping, no repair | 506/506 | 0.4905 | 0.6611 |
| Learned one-proposal selector | 506/506 | 0.4837 | 0.5448 |
| Medoid single proposal | 506/506 | 0.4701 | 0.5214 |
| TextureSAM public checkpoint | 493/506 | 0.4564 | 0.6005 |
| Spectral bipartition | 506/506 | 0.4309 | 0.5933 |
| Greedy similarity merge | 506/506 | 0.4287 | 0.5224 |
| Agglomerative grouping | 506/506 | 0.4268 | 0.5902 |
| Affinity-threshold connected components | 506/506 | 0.3527 | 0.3128 |
| Default SAM2.1-small | 506/506 | 0.1630 | 0.2206 |

Frozen-feature diagnostic — **read on ARI**, see `LEGACY_TO_OFFICIAL_RECONCILIATION.md`:

| Representation | mIoU | ARI |
| --- | ---: | ---: |
| SAM2.1-small | 0.4676 | **0.8100** |
| DINOv3-ViT-S/16 | 0.4734 | 0.7632 |
| SAM2.1-large | 0.4482 | 0.7255 |
| Mask2Former-Swin-S | 0.4511 | 0.7109 |
| DINOv2-small | 0.4752 | 0.5525 |
| CLIP ViT-B/32 | 0.4302 | 0.4836 |
| RGB/Lab/Gabor | 0.3892 | 0.4037 |
| Random features | 0.3234 | **0.0003** |

Ground-truth-aided ceilings — never automatic methods:

| Ceiling | mIoU | ARI |
| --- | ---: | ---: |
| Best single proposal | 0.5178 | 0.8101 |
| Best finite-family candidate | 0.5137 | 0.8609 |
| Best top-k union | 0.5004 | 0.6996 |
| Best repair candidate | 0.4909 | 0.7432 |
| Best grouped candidate | 0.3490 | 0.2563 |

## Same evaluation does not mean same supervision

All 23 rows share one scoring function. They differ in whether ground truth was used **upstream, to
build or select the prediction**: the 8 frozen-feature rows and the 10 automatic rows use none; the 5
ceiling rows use ground truth to pick the best candidate and are ceilings, not methods. The
`gt_used_to_build_prediction` column carries this distinction on every row.
