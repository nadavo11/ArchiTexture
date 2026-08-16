# Family-A proposal claim audit

**Scope.** The audit request asked me to verify four values that the phase-1 writing pass was said to
rely on: best singleton `0.8899 / 0.8101`, texture-homogeneity fixed rule `0.8045 / 0.7003`, a gap of
`0.0854` mIoU, and a finite-family oracle `0.9197 / 0.8416`.

**Headline result: one of the four verifies. Two do not exist in this repository, and the fourth is
wrong.**

| Claimed value | Status | What the artifacts actually say |
| --- | --- | --- |
| Best singleton `0.8899 / 0.8101` | **VERIFIED** | 0.889871 / 0.810135 on matched-253 |
| Texture-homogeneity fixed rule `0.8045 / 0.7003` | **NOT VERIFIED** | This baseline was **never run**. Recorded `BLOCKED`. |
| Gap `0.0854` mIoU | **NOT VERIFIED** | Depends on the missing value above |
| Finite-family oracle `0.9197 / 0.8416` | **NOT VERIFIED — contradicted** | The artifact gives **0.931946 / 0.860926** on matched-253 |

## How each was checked

Source of truth: `results/proposal_availability/per_image_availability.csv`, 256 rows, one per RWTD
image, columns `best_single_iou`, `best_single_ari`, `best_component_iou`, `best_component_ari`,
`best_family_iou`, `best_family_ari`, `final_iou`, `final_ari`, `selected_single_iou`.

Recomputed by unweighted mean over the rows, on both populations:

| Candidate family | full-256 | matched-253 |
| --- | --- | --- |
| Best single proposal | 0.887980 / 0.808329 | **0.889871 / 0.810135** |
| Best grouped component | 0.686219 / 0.257531 | 0.687130 / 0.256256 |
| Best finite-family candidate | 0.931710 / 0.859667 | **0.931946 / 0.860926** |
| Deployed final (automatic) | 0.764184 / 0.680376 | 0.768235 / 0.684167 |
| Learned single selector (automatic) | 0.699307 | 0.702685 |

The full-256 column reproduces `paper/tables/oracle_recoverability.tex` (0.8880, 0.6862, 0.9317) and
`paper/tables/proposal_results.tex` (0.7642, 0.6993) exactly, which certifies the recomputation.

### The two missing values

A whole-repository numeric scan (all `.json`, `.csv`, `.md`, `.tex`, tolerance 5e-5, excluding vendored
`_python_deps` and the two large recovery mirrors) found **no aggregate anywhere** equal to 0.8045,
0.9197, 0.8416, or 0.0854. The only matches are coincidental per-image cells in unrelated per-image
CSVs.

`results/proposal_baselines/summary.csv` records the texture-homogeneity rule explicitly:

```
F3_texture_homogeneity,requires per-proposal geometry / learned selector,,,BLOCKED
```

and `results/proposal_baselines/report.md` explains why: at the time that suite was built the deployed
proposal bank was off-disk, so per-proposal geometry was unavailable. That report is now **stale** —
the bank has since been recovered (content digest `bbee5007...`, 9,740 masks) — but the baseline was
never subsequently run, and no artifact for it exists.

**Conflict to escalate:** the audit request describes a phase-1 writing state built on values this
repository cannot produce. I did not manufacture them. If a phase-1 draft really contains
`0.8045 / 0.7003` and `0.9197 / 0.8416`, those numbers must be traced to their source or removed
before submission.

## Confirmations requested

| Question | Answer | Evidence |
| --- | --- | --- |
| Exact population = matched-253? | **Yes**, and it is bit-identical to the Family-B common-253 set | Both are all 256 RWTD IDs minus {38, 362, 443}; verified by set comparison against `outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv` |
| Same proposal bank? | **Yes** | All availability rows derive from the recovered deployed bank, digest `bbee5007889dd274855a63be33c52a561cbae9152e4e766750458acd0530224c`, 9,740 masks, mean 38.05/image |
| Same Family-A evaluator? | **Yes** | Per-image permutation-invariant partition mIoU/ARI, one implementation |
| Is best singleton GT-aided? | **YES — it is an oracle** | The best proposal is chosen by maximising IoU against `Y`. It is a ceiling, never a method |
| Is texture homogeneity fully automatic? | **Unanswerable — it does not exist** | `BLOCKED` in `results/proposal_baselines/summary.csv` |
| Is the finite-family result GT-aided? | **YES — it is an oracle** | Same construction over a larger candidate set |
| Exact candidate family behind the finite-family number | Union of single proposals, learned grouped components, and top-k unions, with a mean of **51.945** upper candidates per image (`results/proposal_availability/candidate_family_summary.csv`) | Value is 0.9317 full-256 / 0.9319 matched-253, **not** 0.9197 |

## SAFE PAPER WORDING

> On the same 253 images and under the same partition-invariant evaluator, a ground-truth-selected
> best single proposal from the frozen deployed bank reaches 0.8899 mIoU / 0.8101 ARI, while the
> automatic pipeline operating on that identical bank reaches 0.7682 mIoU / 0.6842 ARI. The
> 0.1217 mIoU shortfall is therefore a selection-and-grouping loss, not a proposal-availability
> loss: the bank already contains a mask that scores far higher than the one the method commits to.

The same sentence on full-256, if the paper prefers to stay on that population throughout:

> A ground-truth-selected best single proposal reaches 0.8880 mIoU / 0.8083 ARI, while the automatic
> pipeline on the identical bank reaches 0.7642 mIoU / 0.6804 ARI, a 0.1238 mIoU shortfall.

Both variants are fully supported. **Pick one population and state it.**

## DO NOT SAY

- **"a fixed texture-homogeneity rule reaches 0.8045 / 0.7003"** — the experiment does not exist.
- **"the finite-family oracle reaches 0.9197 / 0.8416"** — the artifact says 0.9319 / 0.8609
  (matched-253) or 0.9317 / 0.8597 (full-256).
- **"the gap is 0.0854 mIoU"** — no supported computation yields this.
- **"best singleton is a baseline / method / model"** — it selects with ground truth. Always call it
  a ceiling, an oracle, or an availability diagnostic.
- **"a good proposal is available on 95.7% of images, so selection is the only problem"** — the
  `>=0.5` coverage figure (245/256) and the mean-mIoU figure measure different things, and 2/256
  images have no suitable finite-family candidate at all.
- **"the automatic method underuses the bank by 0.0854/0.1217/0.1238"** without naming the
  population — the three numbers differ only by population and are easy to mix up.
- Anything that compares these Family-A values to the Family-B values (0.4645, 0.4684, 0.1630).
