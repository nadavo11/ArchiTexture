# Final review-risk coding report

Everything resolvable from existing predictions, artifacts, and repository history has been resolved.
Items needing genuinely new evidence are isolated in §8.

---

## 1. TextureSAM paired statistics

**Paired test was possible.** The released evaluator already computes a score for every
(image, ground-truth region) pair internally; extracting its own results dictionary gives per-region
values with no reimplementation. Averaging them reproduces each published aggregate to ~1e-16.

**Result — ARI DIFFERENCE STATISTICALLY SUPPORTED**, on the regions both methods score (n = 426),
seed 0, 20,000 bootstrap resamples and 20,000 permutations:

| Metric | Ours | TextureSAM | Mean diff | 95% CI | Perm. p | Win/Tie/Loss |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| **ARI** | 0.701306 | 0.601776 | **+0.099530** | **[+0.073017, +0.126969]** | **0.00005** | 321 / 0 / 105 |
| mIoU | 0.464469 | 0.423979 | +0.040490 | [+0.004659, +0.075961] | 0.02845 | 245 / 0 / 181 |

This exactly reproduces the retained `final_minus_baseline` row (+0.0405 / +0.0995, 245/0/181,
321/0/105), independently confirming the paper's existing figure.

**Two things that must be said alongside it.** First, the released evaluator scores each method only
on the regions **its own** masks overlap — TextureSAM 493 of 506, ours 426 — so the headline
0.4645 vs 0.4684 numbers are averages over *different* region sets, and the paired comparison is
necessarily restricted to the 426 shared ones. Second, if uncovered regions are instead charged zero,
the ARI advantage disappears (−0.0103, CI [−0.0456, +0.0251]) and mIoU turns significantly negative
(−0.0671, CI [−0.1079, −0.0273]). The mIoU difference **changes sign** across conventions, so no mIoU
claim is defensible in either direction.

**Paper-safe sentence:**

> On the 253 shared images, we compare per ground-truth region using the released evaluator. Over the
> 426 regions both methods score, our readout improves ARI by +0.0995 (95% bootstrap CI
> [+0.0730, +0.1270], paired permutation p < 0.001, better on 321 of 426 regions), indicating more
> coherent partitions. We make no claim on mIoU: the released evaluator scores each method only on the
> regions its own masks overlap, and because our method emits a single mask per image while the
> comparator emits several, the mIoU ordering depends on how uncovered regions are treated.

Detail: `artifact/audits/texturesam_paired_comparison.md` · `.json` · `texturesam_paired_per_region.csv`

## 2. Threshold provenance

**Known — clean.** All four learned thresholds are selected by a deterministic sweep on a **synthetic**
validation split, with the selection code present in the released bundles: pair compatibility 0.44
(max F1 over [0.30, 0.80]); set scorer 0.30 (max recall at precision ≥ 0.90 over [0.30, 0.88]);
coverage scorer 0.35 (max F1 over [0.35, 0.86]); partition scorer 0.41 (max F1 over [0.30, 0.88]).
The repair step uses the classifier's default 0.5 boundary and ranks by raw predicted gain. **None
touches the evaluation benchmark.** The candidate-family constants (merge 0.50; weights
0.65 / 0.30 / 0.20; dilation 3) are verbatim the library's `MergeConfig` class defaults, not bespoke
choices.

**Unknown — say so.** The 0.50 failure-audit threshold, the 24-pixel area floor, the k ≤ 6 union cap,
and five taxonomy constants (0.30, 0.05, 0.05, 0.15, 0.05) are hard-coded literals with **no recorded
derivation**. They first appear in the earliest commit in this repository, and no earlier history
exists here. Mitigating: a **T = 0.7 sensitivity already exists and ships**
(`results/failure_audit/threshold_sensitivity.csv`), so the 0.50 choice is not load-bearing.

**No current paper sentence overstates independence** — because none discusses thresholds at all. The
risk is omission, not overstatement. Safe wording: `artifact/audits/threshold_provenance.md`.

## 3. Existing sensitivity evidence

**Five of six reviewer questions are already answered from completed work. No new experiment needed
for any of them.**

| Question | Evidence | Result |
| --- | --- | --- |
| Feature layer | Yes, final protocol | `fpn_2` 0.8901 > `fpn_1` 0.5641 > `fpn_0` 0.4776 |
| Spatial resolution | Yes, final protocol | Matched 64×64: ordering unchanged |
| Multiscale fusion | Yes, final protocol | Best fusion null (ΔmIoU −0.0105, CI crosses 0) |
| Clustering initialization | Yes, earlier 227-image protocol | 5 seeds, spread **0.0225** mIoU |
| Clustering algorithm | Yes, earlier protocol | Spectral **0.8132** vs k-means **0.8466** |
| Alternative `K` | Yes, earlier protocol | K=3 collapsed **0.7574** vs K=2 **0.8466** |
| **Distance metric** | **NONE** | Never run — see §8 |

Caveat the writer must respect: the initialization / algorithm / `K` rows come from one earlier study
on a **227-image split with an older probe implementation** (its k-means baseline is 0.8466, not
0.8901). Usable as directional evidence, **not poolable** with the main table. Suggested appendix
sentence: `artifact/audits/sensitivity_evidence_matrix.md`.

## 4. Citation / asset attribution — writer must fix

**The headline table names six frozen representations and cites none of them.**
`paper/tables/feature_parity.tex` and `sections/04_feature_space_recovery.tex` contain zero `\cite`
commands, and `refs.bib` has **no entry** for DINOv2, DINOv3, CLIP, or Mask2Former. SAM 2.1 is cited
(`ravi2024sam2`) but never where it is used as a control.

Four ready-to-paste BibTeX entries are in `artifact/audits/representation_asset_attribution.md`, along
with the exact checkpoints in use (`facebook/sam2.1-hiera-small`, `facebook/sam2.1-hiera-large`,
`facebook/dinov3-vits16-pretrain-lvd1689m`, `facebook/dinov2-small`, `openai/clip-vit-base-patch32`,
`facebook/mask2former-swin-small-coco-instance`). Verify the entries against publication records —
this machine has no network access.

Only SAM2.1-small has a pinned revision recorded anywhere. Do not claim revision-level pinning for the
other five.

## 5. License / terms

**Confirmed:** the generated bridge dataset is **CC BY 4.0**, declared consistently in
`datasets/CSTD/README.md`, `dataset-metadata.json`, and `croissant.json`. The Hub mirror of the
evaluation set declares **`cc-by-4.0`** in its dataset card.

**NOT FOUND** (no local metadata, nothing inferred): the upstream evaluation snapshot, the synthetic
supporting benchmark, the procedural training scenes, the comparator checkpoint, DTD, the aerial
breadth set, and **all six backbone checkpoints** — the Hugging Face cache holds only weights and
configs, no model card or LICENSE file for any of them.

**AMBIGUOUS:** the upstream chain behind the generated set (base diffusion model + source textures).
Declaring CC BY 4.0 on the release does not resolve it.

The manuscript currently contains **no license or terms section at all** — zero hits for `licen`,
`terms`, `redistribut`. So nothing is incorrect; something is missing. Safe wording if a section is
added: `artifact/audits/data_asset_license_audit.md`.

## 6. Reproducibility scope

**No overreach found by the requested search.** The two matching sentences —
`REPRODUCIBILITY.md:37` and `README.md:35`, both asserting all 256 predictions reproduce
byte-identically — are **verified true**. No replacement needed.

The one genuine overreach is narrower and was already identified: `sections/09` promises the analysis
command regenerates "the paper tables", which sweeps in the aerial-imagery appendix table whose source
files are not packaged. Scoped replacement in `FINAL_CODING_CLOSURE_FOR_WRITER.md` §E.

## 7. Package audit

**PASS WITH BLOCKERS.**

Clean: withdrawn values `0.8045` / `0.7003` / `0.0854` / `0.9197` / `0.8416` appear **zero** times as
claims; no `TODO` / `FIXME` / `XXX` / `CODING-AUDIT` / `??`; no author-identifying strings in the
manuscript; all documented commands and config paths resolve; no missing manuscript assets.

Blockers:

- **B1** — `/home/galoren/...` paths persist in many shipped artifact files, and several directory
  names carry a personal identifier. Redaction was clearly intended (`<HOME>`, `<REDACTED_PATH>`
  appear elsewhere) but is incomplete. **Anonymity decision needed.**
- **B2** — two of my own writer-handoff files contain local absolute paths. Trivial to trim if the
  whole tree ships.
- **B3** — `data_docs/README.md` still addresses the **NeurIPS 2026** submission and links a NeurIPS
  review dataset, contradicting the WACV framing everywhere else. Update or drop.
- **B4** — `REPRODUCIBILITY.md:40` advertises the deployed-inference command **without `--repath`**,
  which cannot run. Correct form: `--repath --compare`. Related: `--repath` invalidates its own
  checksum gate, so the command succeeds once per freshly unpacked copy.

Informational: the deployed-inference assets are outside version control, so a clean checkout cannot
run that reproduction; three manuscript files are orphaned from `main.tex`.

Detail: `artifact/audits/final_package_static_audit.md`.

## 8. Review concerns still genuinely unresolved

**STILL APPLIES — NOT RESOLVABLE WITHOUT NEW EXPERIMENT:**

1. **Distance-metric sensitivity.** No euclidean run exists. The flag already exists
   (`control_feature_probe.py --metric euclidean`), so this is cheap, but it is a new experiment and
   was out of scope here. Request explicitly if wanted.
2. **Texture-homogeneity fixed rule.** Still never run; still recorded `BLOCKED`. Explicitly excluded
   from this pass.
3. **Initialization / algorithm / `K` on the final protocol.** Evidence exists only on the older
   227-image protocol. Re-running those three on the 253-image final protocol would let them into the
   main paper rather than a hedged appendix paragraph. Not required — the directional conclusion is
   already supported.
4. **Independent development protocol.** Unchanged and unresolvable from artifacts: the frozen pyramid
   level was fixed after exploratory comparisons on the evaluation benchmark, and no archived
   development split exists. Only a new held-out protocol would close it.
5. **Second natural-image benchmark.** The primary claim still rests on one natural benchmark. The
   aerial appendix check is not packaged and is not a substitute.

**Not a blocker but worth knowing:** the paired analysis exposed that the released evaluator scores
methods on different denominators depending on how many masks they emit. That is a property of the
upstream metric, not of our method, and it is now documented rather than hidden — but a sharp reviewer
may raise it, and §1's wording is written to pre-empt exactly that.
