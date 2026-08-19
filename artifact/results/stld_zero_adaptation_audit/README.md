# STLD ZERO-ADAPTATION AUDIT — **NOT PAPER-FACING**

**Verdict: `FAIL — PURGE STLD`.** See `STLD_PURGE_REPORT.md`.

This directory is deliberately **not** named `official_*`. Nothing in it may be cited by
the manuscript or read by the paper-generation pipeline. It exists to record what the
zero-adaptation admission audit actually found.

## Nothing was trained or selected on STLD

There is **zero** STLD supervision anywhere in this package:

- no STLD-specific training, weights, threshold, or parameter;
- no STLD-specific proposal filtering or candidate construction;
- no added feature, no removed stage, no route-specific repair logic;
- no parameter chosen after looking at STLD;
- no alternate evaluator, no matched subset.

The only STLD-specific code is `scripts/stld_zero_adaptation/stld_adapter.py`, which
enumerates images, hashes them, and hands each one to the frozen probe as a PIL RGB image.
It performs no resizing, cropping, normalization, or preprocessing of its own — whatever
preprocessing occurs is whatever the frozen RWTD method already does internally.

Ground truth is loaded by the released upstream `load_gt_masks_as_instances`, **unmodified**,
pointed at STLD's label directory. STLD labels are two-valued, disjoint, tiling, 256×256,
with no ignore class — structurally identical to RWTD ground truth — so no conversion of
any kind is applied.

## Population

- **All 200 canonical STLD images / 400 annotated regions.** Not `common-182`.
- Population digest: `da2d83235ea80164265d59481ba9f38f597e17dc7fd0d7346993314b3dfc3301`
- Per-file hashes: `STLD_population_manifest.csv`
- Missing-output policy is the RWTD one: a region with no eligible prediction contributes
  **0**, and stays in the denominator. Image `134` produced no SAM masks and was retained.

## Evaluator

- `scripts/eval_rwtd_unified.py::score_method` — the **same function object**, imported,
  not reimplemented. Verified by identity assertion in `validate_stld_package.py`.
- SHA-256 recorded in `rwtd_frozen_config.json`.
- **RWTD regression is exact.** The one-line dataset-agnostic change (`506` →
  `sum(len(v) for v in gt.values())`) reproduces all 23 official RWTD rows and all 506×23
  per-region values **byte-identically**.

## Results — all rows automatic, none GT-aided

Full population, N = 400 regions unless noted.

### Frozen-feature diagnostic (run unchanged; read on ARI)

| Representation | STLD mIoU | STLD ARI | RWTD mIoU | RWTD ARI |
| --- | ---: | ---: | ---: | ---: |
| SAM2.1-small | 0.4374 | **0.7500** | 0.4676 | **0.8100** |
| Mask2Former-Swin-S | 0.4211 | 0.6842 | 0.4511 | 0.7109 |
| DINOv3-ViT-S/16 | 0.4183 | 0.6286 | 0.4734 | 0.7632 |
| SAM2.1-large | 0.3904 | 0.5235 | 0.4482 | 0.7255 |
| DINOv2-small | 0.4129 | 0.3849 | 0.4752 | 0.5525 |
| CLIP ViT-B/32 | 0.3527 | 0.2107 | 0.4302 | 0.4836 |
| RGB/Lab/Gabor | 0.3067 | 0.0847 | 0.3892 | 0.4037 |
| Random features | 0.2933 | **0.0001** | 0.3234 | **0.0003** |

### Raw proposal baseline

| Method | N | STLD mIoU | STLD ARI | RWTD mIoU | RWTD ARI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default SAM2.1-small | 394/400 | 0.2866 | 0.4402 | 0.1630 | 0.2206 |

### Rows that could not be produced

Every proposal-dependent row. Not attempted, because attempting them would have required
an STLD-specific proposal source, which the admission rule forbids.

| Row | Why |
| --- | --- |
| Learned grouping with safe repair | needs an STLD proposal bank; RWTD's generator is unrecoverable |
| Learned grouping, no repair | same |
| Learned one-proposal selector | same |
| Best single proposal (ceiling) | same |
| Best top-k union (ceiling) | same |
| Best finite-family candidate (ceiling) | same |
| Best repair candidate (ceiling) | same |
| Best grouped candidate (ceiling) | same |
| TextureSAM public checkpoint | no retained STLD bank; inference pipeline not present |

## Answers to the audit questions

1. **Does the unchanged frozen feature diagnostic expose the STLD partition?**
   **Yes, clearly.** SAM2.1-small reaches ARI 0.7500 against 0.0001 for random features —
   a headroom of **+0.7499**, versus **+0.8096** on RWTD. The representation ordering also
   transfers: Spearman ρ between STLD and RWTD across the eight representations is
   **0.929 on ARI** (p = 0.0009) and **0.786 on mIoU** (p = 0.021). The same
   representation wins on both datasets, and the same one is at chance on both.

2. **How poor is the unchanged default SAM proposal output?** Poor in absolute terms
   (0.2866 / 0.4402) but **markedly better than on RWTD** (+0.1237 mIoU, +0.2195 ARI).
   Off-the-shelf SAM finds substantially more of the STLD partition than the RWTD one.

3. **How good is the unchanged RWTD-trained automatic proposal readout?** **Unobtainable.**
4. **How strong is the best single frozen proposal?** **Unobtainable.**
5. **How strong is the finite proposal-family ceiling?** **Unobtainable.**
6. **What is the automatic-to-availability gap?** **Unobtainable** — it is the difference
   of two quantities neither of which can be computed. Any number offered for it would be
   fabricated.

7. **Is STLD qualitatively different from RWTD?** The evidence available says **yes, it is
   easier and more coherent**, but the specific claim the paper wants to make — that a
   single coherent proposal accounts for more of the available evidence on STLD, whereas
   RWTD requires assembly — is **exactly** the claim that requires the proposal ceilings,
   and those are unobtainable. The one directional signal that survives is indirect: raw
   SAM does much better on STLD than on RWTD, consistent with a single coherent
   foreground. The mIoU compression across all STLD rows is likely an area effect — STLD's
   mean foreground area ratio is 0.153 — and not evidence about method quality.

8. **Does STLD provide a genuinely useful supporting finding?** **Not as things stand.**
   What is cleanly reproducible on STLD — the frozen-feature diagnostic — reproduces the
   RWTD finding rather than extending it. It is a second dataset showing the same thing,
   with a smaller effect. The one place STLD could have carried genuine weight is the
   proposal-availability story, and that is precisely the part that cannot be run. The
   paper loses little by dropping STLD, and would be misrepresenting its method by keeping
   the historical numbers.

## Contents

| File | What it is |
| --- | --- |
| `README.md` | This file |
| `STLD_PURGE_REPORT.md` | The verdict, its basis, and every location to remove or archive |
| `manifest.json` | Machine-readable package manifest and verdict |
| `rwtd_frozen_config.json` | Frozen RWTD source of truth: paths, hashes, checkpoints, parameters |
| `STLD_population_manifest.csv` | All 200 images and labels with SHA-256 |
| `stld_all_experiments_unified.csv` | The 9 scored rows |
| `stld_all_experiments_unified_per_region.csv` | 400 regions × 9 rows |
| `stld_scored_rows.json` | The same summary, machine-readable |
| `stld_feature_probe_masks/` | 8 × 200 predictions (gitignored; checksums committed) |
| `stld_feature_probe_masks/stld_feature_mask_checksums.json` | SHA-256 of every prediction |
| `SHA256SUMS` | Checksums for every committed file in this package |

## Reproduce

```bash
python scripts/reproduce_stld_zero_adaptation.py            # validate + full report
python scripts/reproduce_stld_zero_adaptation.py --rerun    # also regenerate masks (GPU)
```

Validation only:

```bash
python scripts/stld_zero_adaptation/validate_stld_package.py
```
