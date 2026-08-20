# SHARED-GENERATOR RWTD/STLD CONTROL EXPERIMENT

**Supporting controlled experiment. Not `official_*`. Does not replace the official
recovered RWTD result in `artifact/results/official_rwtd_unified/`.**

One frozen deterministic proposal-generation configuration was run from scratch on both
RWTD and STLD. Both banks were built with the same tool and the same arguments. The same
frozen RWTD-trained readout was applied to both. The same five pre-existing availability
ceilings were computed for both. Everything was scored by the one unified binary-partition
evaluator. **Only the input dataset changed.**

## What is identical across the two datasets

| Component | Shared? |
| --- | --- |
| Proposal generator code | yes -- same file hashes, recorded in `frozen_generator_config.json` |
| Generator config | yes -- ONE file, `shared_generator.yaml`; dataset chosen only by `--input_dir` |
| Prompt template | yes -- `areas with {w} texture` |
| Prompt vocabulary | yes -- static 101-word DTD+PTD list, hash `04f66e1e…` |
| VLM / OpenWorldSAM checkpoints | yes |
| Seeds / determinism settings | yes -- seed 42, `deterministic: true`, greedy decoding |
| Bank build rules | yes -- same tool, `--min-area 16`, `--max-per-image 120`, one source root each |
| Frozen readout weights | yes -- all six bundles hash-matched to the deployed-pipeline report |
| Availability/oracle definitions | yes -- the five pre-existing shared definitions |
| Evaluator | yes -- the same `score_method` function object |
| Dataset-specific tuning | **none, on either dataset** |

Nothing was changed after results began arriving. The frozen config was written before the
first number existed.

## Populations

- RWTD: the canonical **253 images / 506 regions** the unified evaluator uses.
- STLD: the full canonical **200 images / 400 regions**. No `common-182`.
- Missing-output policy is the RWTD one on both: a region with no eligible prediction
  contributes 0 and stays in the denominator. No image was dropped on either dataset.

Population digests: RWTD `4a2f54ce…`, STLD `da2d8323…`.

## Proposal banks

| | RWTD | STLD |
| --- | ---: | ---: |
| images | 256 | 200 |
| proposals written | 6,629 | 4,940 |
| per image, mean | 25.895 | 24.700 |
| per image, median | 24.0 | 24.0 |
| per image, min / max | 18 / 36 | 22 / 36 |
| duplicates skipped | 0 | 0 |
| pruned by cap | 0 | 0 |
| empty banks | 0 | 0 |

The generator produces banks of closely comparable density on both datasets. **The STLD
bank is not degenerate**, which is the precondition for everything below.

For reference, the historical deployed RWTD bank held 9,740 masks at 38.05/image, but it
was a union of **seven** differently-configured runs with 1,843 duplicates. This experiment
deliberately uses one clean run, so its RWTD numbers are lower than the official package's.
That difference is reported, not corrected.

## Results

All rows scored by the unified binary-partition evaluator.

| Dataset | Method / readout | GT-aided | N | mIoU | ARI |
| --- | --- | --- | ---: | ---: | ---: |
| RWTD | Raw generator output | no | 506/506 | 0.3681 | 0.2986 |
| RWTD | Frozen readout: Stage-A core | no | 506/506 | 0.3839 | 0.3882 |
| RWTD | Frozen readout: Stage-A + safe repair | no | 506/506 | 0.3907 | 0.4109 |
| RWTD | Best single proposal | yes | 506/506 | 0.5063 | 0.6087 |
| RWTD | Best grouped candidate | yes | 506/506 | 0.3737 | 0.3346 |
| RWTD | Best top-k union (k≤6) | yes | 506/506 | 0.4671 | 0.5942 |
| RWTD | Best repair candidate | yes | 506/506 | 0.4639 | 0.6459 |
| RWTD | Best finite-family candidate | yes | 506/506 | 0.4814 | 0.7390 |
| STLD | Raw generator output | no | 400/400 | 0.3486 | 0.2361 |
| STLD | Frozen readout: Stage-A core | no | 400/400 | 0.2932 | 0.0323 |
| STLD | Frozen readout: Stage-A + safe repair | no | 400/400 | 0.2948 | 0.0421 |
| STLD | Best single proposal | yes | 400/400 | 0.4119 | 0.5983 |
| STLD | Best grouped candidate | yes | 400/400 | 0.2925 | 0.0302 |
| STLD | Best top-k union (k≤6) | yes | 400/400 | 0.3743 | 0.4330 |
| STLD | Best repair candidate | yes | 400/400 | 0.3600 | 0.3960 |
| STLD | Best finite-family candidate | yes | 400/400 | 0.3836 | 0.4870 |

### A note on the oracle rows

The official unified RWTD analysis does not define separate top-1/3/5/10 union-oracle rows;
it defines a single best top-k union over k≤6. To preserve exact methodological identity,
no new per-k rows were introduced for this experiment.

The finite-family ceiling can score *below* best-single on mIoU because `_select_best`
maximizes the pipeline's internal permutation-invariant IoU while these tables report the
unified evaluator. This inversion is a property of the pre-existing definitions and is
present in the official RWTD package too (best-single 0.5178 vs family 0.5137 mIoU). It is
not introduced here.

## Gap comparison

| Gap (ARI) | RWTD | STLD | STLD − RWTD |
| --- | ---: | ---: | ---: |
| best single − raw | +0.3102 | +0.3622 | +0.0520 |
| **automatic − raw** | **+0.1123** | **−0.1940** | **−0.3063** |
| best single − automatic (selection gap) | +0.1979 | +0.5562 | +0.3584 |
| family ceiling − automatic (assembly gap) | +0.3281 | +0.4449 | +0.1167 |
| **family ceiling − best single (assembly headroom)** | **+0.1303** | **−0.1114** | **−0.2416** |
| repair gain over Stage-A core | +0.0227 | +0.0098 | −0.0129 |

| Gap (mIoU) | RWTD | STLD | STLD − RWTD |
| --- | ---: | ---: | ---: |
| best single − raw | +0.1382 | +0.0633 | −0.0748 |
| automatic − raw | +0.0226 | −0.0537 | −0.0763 |
| best single − automatic | +0.1156 | +0.1171 | +0.0015 |
| family ceiling − automatic | +0.0907 | +0.0888 | −0.0019 |
| family ceiling − best single | −0.0249 | −0.0283 | −0.0034 |
| repair gain over Stage-A core | +0.0068 | +0.0017 | −0.0052 |

## The eight questions, answered numerically

1. **Does the same generator create a useful STLD proposal bank?** Yes. 4,940 proposals,
   24.70/image against RWTD's 25.90, every one of the 200 images covered, minimum 22
   proposals, no empty banks, no duplicates.

2. **Does best-single beat raw output on STLD?** Yes, substantially: **+0.3622 ARI**
   (0.2361 → 0.5983) and +0.0633 mIoU. The answer is present in the STLD proposal space.

3. **STLD automatic-to-best-single gap:** **+0.5562 ARI**, +0.1171 mIoU.

4. **STLD automatic-to-family-ceiling gap:** **+0.4449 ARI**, +0.0888 mIoU.

5. **Versus RWTD:** the selection gap is **2.8× larger** on STLD (+0.5562 vs +0.1979 ARI).
   The mIoU gaps are nearly identical (+0.1171 vs +0.1156), so the divergence is almost
   entirely in partition structure, not region overlap.

6. **Is STLD more "single coherent proposal available" than RWTD?** **Yes, and the sign
   flips.** On RWTD, assembling candidates beats the best single proposal by **+0.1303 ARI**.
   On STLD, the best single proposal *beats* the entire finite family by **−0.1114 ARI**.
   A 0.2416 ARI swing. On STLD one coherent proposal already carries the partition;
   on RWTD it does not and assembly adds real information.

7. **Does the unchanged RWTD-trained readout transfer to STLD?** **No. It transfers
   negatively.** On RWTD it improves over raw output by +0.1123 ARI; on STLD it *degrades*
   it by −0.1940 ARI (0.2361 → 0.0421), a −0.3063 swing. The mechanism is measured, not
   inferred: the frozen readout predicts a foreground fraction of **mean 0.874, median
   0.952** on STLD (35/200 images >99% of the frame) against an STLD ground-truth
   foreground ratio of ≈0.153. The RWTD-trained selector expects roughly balanced two-region
   partitions and selects near-whole-image proposals on STLD's small-foreground scenes.
   Raw generator output, with no learned selection, sits at mean 0.256 / median 0.160 and is
   far closer to truth.

8. **Genuinely interesting mechanistic contrast, or just another score?** A real contrast,
   in two parts: the assembly-headroom sign flip (Q6) and a measured, mechanistically
   explained negative-transfer limitation (Q7). Neither is a benchmark score. Both are
   diagnostic statements about proposal-space structure and about what the learned readout
   has actually internalized.

## Honest reading

This experiment does **not** show the method working on a second dataset. It shows the
opposite for the automatic readout, and it says why. What it does establish, under an
actually shared method, is that STLD's partition is available in the proposal space
(+0.3622 ARI over raw) and is carried by a *single* proposal, whereas RWTD's requires
assembly. If STLD enters the paper it must enter as a diagnostic control carrying that
negative-transfer limitation stated plainly -- not as a second benchmark result.

## Contents

| File | What it is |
| --- | --- |
| `README.md` | This file |
| `frozen_generator_config.json` | The frozen configuration, hashes, vocabulary, determinism notes |
| `rwtd_population_manifest.csv`, `stld_population_manifest.csv` | Full populations with per-file SHA-256 |
| `proposal_bank_statistics.json` | Bank statistics for both datasets |
| `rwtd_shared_control_results.csv`, `stld_shared_control_results.csv` | Aggregate rows |
| `*_shared_control_per_region.csv` | Per-region scores |
| `gap_analysis.json` | The gap comparison, machine-readable |
| `prediction_hashes.json` | SHA-256 of every scored prediction |
| `SHA256SUMS` | Checksums for the package |

Proposal banks and prediction masks are large and live outside the repository under
`/home/nada/shared_gen_control/`; they are fully checksummed in `prediction_hashes.json`.

## Reproduce

```bash
python scripts/reproduce_shared_generator_rwtd_stld.py --validate       # checks only
python scripts/reproduce_shared_generator_rwtd_stld.py --evaluate-only  # score + tables
python scripts/reproduce_shared_generator_rwtd_stld.py --generate       # full rerun (GPU, ~2.5h)
```

Bit-exact regeneration is **not** claimed: SAM2's positional encoding uses
`cumsum_cuda_kernel`, which has no deterministic CUDA implementation, so
`torch.use_deterministic_algorithms` runs in `warn_only` mode. This affects both datasets
identically and does not weaken the control. The same warning appears in the retained
historical run logs.
