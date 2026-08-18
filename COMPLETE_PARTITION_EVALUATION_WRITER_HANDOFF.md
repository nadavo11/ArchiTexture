# Complete-partition evaluation — writer handoff

**Q1. Can all automatic methods now be evaluated under one fair primary comparison? — YES**, with one
stated caveat (§G).

**Q2. Is complete-partition serialization merely an explicit representation of the already-defined
output, rather than a new post-processing method? — YES.** Evidence in §A.

**Q3. Should the paper use this as the primary automatic RWTD table? — YES — RECOMMENDED.**

---

## A. Output semantics

| Method | Saved artifact | Actual output | Complement implied? |
| --- | --- | --- | --- |
| Default SAM2.1-small | 37.8 masks/image, 2.0% mean area | proposal set | **No** |
| TextureSAM public checkpoint | 3.89 masks/image, 15.0% mean area | mask set | **No** |
| Learned grouping with safe repair | 1 mask/image, 31.6% | binary partition | **Yes** |
| Learned grouping, no repair | 1 mask/image, 33.2% | binary partition | **Yes** |
| Learned one-proposal selector | 1 mask/image, 35.0% | binary partition | **Yes** |
| Medoid single proposal | 1 mask/image, 45.0% | binary partition | **Yes** |
| Agglomerative grouping | 1 mask/image, 55.1% | binary partition | **Yes** |
| Spectral bipartition | 1 mask/image, 53.3% | binary partition | **Yes** |
| Greedy similarity merge | 1 mask/image, 50.5% | binary partition | **Yes** |
| Affinity-threshold connected components | 1 mask/image, 72.5% | binary partition | **Yes** |

No method was ambiguous. **All seven partition methods were treated identically** — the serialization
was not applied selectively to ours.

**Why Q2 is YES.** Three independent sources agree that the saved file is one side of an
already-defined partition:

1. `paper/sections/03_problem_formulation.tex` defines the automatic output as `Ŷ_auto = R(x, P(x))`
   against a target `Y ∈ {0,1}^{H×W}` — a full binary partition.
2. The deployed runner writes a single binary array per image
   (`write_binary_mask(out_masks / f"{image_id}.png", pred)`); the export step names it
   `mask_0_{image_id}.png`. The file carries one side; the object is a partition.
3. `texturesam_v2/metrics.py::rwtd_invariant_metrics(pred, gt)` — the project's own partition metric —
   already takes the single saved mask and scores it against both `g` and `1-g`.

Nothing is added, removed, smoothed, re-thresholded, resized, matched, or selected. The complement of
a binary partition is not new information; it was simply never written to disk.

## B. Final unified automatic table

253 images · 506 annotated regions · fixed denominator.

| Method | Eligible regions | mIoU | ARI |
| --- | ---: | ---: | ---: |
| **Learned grouping with safe repair** | 506 / 506 | **0.4935** | **0.6842** |
| Learned grouping, no repair | 506 / 506 | 0.4905 | 0.6611 |
| Learned one-proposal selector | 506 / 506 | 0.4837 | 0.5448 |
| Medoid single proposal | 506 / 506 | 0.4701 | 0.5214 |
| TextureSAM public checkpoint | 493 / 506 | 0.4564 | 0.6005 |
| Spectral bipartition | 506 / 506 | 0.4309 | 0.5933 |
| Greedy similarity merge | 506 / 506 | 0.4287 | 0.5224 |
| Agglomerative grouping | 506 / 506 | 0.4268 | 0.5902 |
| Affinity-threshold connected components | 506 / 506 | 0.3527 | 0.3128 |
| Default SAM2.1-small | 506 / 506 | 0.1630 | 0.2206 |

## C. Paired comparison against TextureSAM

Seed 0, 20,000 bootstrap resamples, 20,000 permutations, over all 506 regions:

| Metric | Mean diff (ours − TextureSAM) | 95% CI | p | W / T / L |
| --- | ---: | --- | ---: | --- |
| mIoU | **+0.0371** | [+0.0117, +0.0627] | 0.005 | 347 / 0 / 159 |
| ARI | **+0.0837** | [+0.0544, +0.1129] | < 0.001 | 362 / 0 / 144 |

### Exact paper-safe wording

> Evaluated on the same 253 images and the same 506 annotated regions, with methods that define a
> binary partition scored using both their predicted region and its complement, our learned readout
> reaches 0.4935 mIoU / 0.6842 ARI against 0.4564 / 0.6005 for the public TextureSAM checkpoint. The
> paired differences are +0.0371 mIoU (95% CI [+0.0117, +0.0627], p = 0.005) and +0.0837 ARI
> (95% CI [+0.0544, +0.1129], p < 0.001).

**Important qualification on the mIoU claim.** After serialization, TextureSAM is the only method
with unscored regions (13 of 506). Restricting the paired test to the 493 regions it does cover:

| Metric | All 506 | Shared 493 only | Share of margin from the 13 misses |
| --- | --- | --- | ---: |
| mIoU | +0.0371, p = 0.005 | **+0.0151, CI [−0.0082, +0.0389], p = 0.21** | **59%** |
| ARI | +0.0837, p < 0.001 | **+0.0655, CI [+0.0370, +0.0940], p < 0.001** | 22% |

So the **ARI advantage is robust** — it survives restriction with a comfortable margin. The **mIoU
advantage is a coverage advantage**: on regions both methods address it is not distinguishable from
zero. Charging zero for an unaddressed region is correct and the headline number stands, but the paper
must not describe the mIoU result as better region overlap. Lead on ARI; report mIoU with this
decomposition attached.

Required companion sentence (do not drop it — see §G):

> This per-region rule averages each region's score over every overlapping mask, so it is sensitive to
> how many masks a method emits: a two-region partition is averaged over 1.8 masks per region against
> 2.9 for the mask-set comparator.

## D. Evaluator definition

> **Fixed-denominator RWTD evaluation with explicit partition serialization.** We score every method
> with the per-region rule released alongside TextureSAM: each annotated region is compared against
> every predicted mask overlapping it, and the region's score is the mean IoU (and mean adjusted Rand
> index) over those masks. We make two things uniform. First, all 253 images and all 506 annotated
> regions enter every method's average, and a region with no overlapping prediction contributes zero;
> the released implementation instead averages only over the regions a method happens to cover, which
> makes its denominator method-dependent. Second, methods whose defined output is a binary partition
> are represented by both of their regions — the saved mask and its complement — rather than by the
> single side that the file format happens to store. Methods that genuinely emit a set of independent
> masks are evaluated as such, unchanged. No matching, aggregation, or candidate-selection rule is
> introduced, and ground truth is never used to construct or orient a prediction.

## E. What changed relative to the released scoring

| Method | Released | + denominator fix | + partition serialization |
| --- | ---: | ---: | ---: |
| Learned grouping with safe repair | 0.4645 / 0.7013 | 0.3910 / 0.5904 | **0.4935 / 0.6842** |
| TextureSAM public checkpoint | 0.4684 / 0.6163 | 0.4564 / 0.6005 | 0.4564 / 0.6005 |
| Default SAM2.1-small | 0.1630 / 0.2206 | 0.1630 / 0.2206 | 0.1630 / 0.2206 |

- **Denominator effect** is an exact rescaling by `regions_scored / 506`: −0.0735 mIoU for our method
  (it was skipping 80 regions), −0.0120 for TextureSAM (13 regions), zero for default SAM.
- **Serialization effect** restores the implicit second region: +0.1025 mIoU and +0.0938 ARI for our
  method, and takes all seven partition methods to full coverage. It does not touch mask-set methods.
- The two effects **partially cancel**. Net, our method moves +0.029 mIoU and −0.017 ARI relative to
  the originally published numbers, so the original values were not simply inflated — they were
  mis-measured in two opposing directions.
- Serialization is **not a blanket boost**: affinity-threshold connected components *falls* from
  0.4618 to 0.3527 mIoU, because its 72.5%-area mask leaves a thin complement that matches neither
  region.

## F. Exact sentence the paper may use

Technically true, and cleared for use:

> All automatic methods are evaluated on the same 253 RWTD images and 506 annotated regions. Methods
> that define a binary partition are scored using both their predicted mask and its complement; missed
> regions contribute zero.

## G. Remaining incompatibilities

1. **The released rule is sensitive to how many masks a method emits.** It averages each region over
   all overlapping masks, so extra weak masks dilute the score. Measured: partition methods 1.79–1.97
   masks per region, TextureSAM 2.91, default SAM 22.01. After serialization this residual asymmetry
   **runs in our favour**, exactly as the pre-serialization gap ran against us. It cannot be removed
   without changing the scoring rule, so it must be disclosed rather than fixed. The companion
   sentence in §C does this.
2. **TextureSAM remains structurally different.** It emits a mask set, not a binary partition, so the
   comparison is between two different output types under one scoring rule. Fair, but not identical in
   kind — worth one clause in the text.
3. **Coverage is still not identical.** Partition methods reach 506/506 by construction; TextureSAM
   reaches 493/506 and is charged zero on the other 13. That is the intended behaviour of the fixed
   denominator, not a defect.
4. **The zero-fill rule now binds on exactly one method.** All seven partition methods reach 506/506
   by construction, so in practice the "missed regions receive zero" clause only ever charges
   TextureSAM. That is the correct behaviour, but a reviewer will notice it applies asymmetrically, and
   it accounts for 59% of the mIoU margin (§C). Disclose rather than wait to be asked.
5. **Non-automatic analyses still use a different evaluator** and should not be folded in: the
   frozen-feature diagnostic, both ground-truth-aided availability ceilings, and the failure audit.
   Do not write "all analyses in the paper use the same evaluator" — that remains false.

## H. Terminology

Use **explicit binary-partition serialization**, or the plain-language form: *"For methods that output
one side of a binary partition, we evaluate that mask together with its complement."*

Do **not** call it repaired evaluation, corrected predictions, improved predictions, post-processing,
or complement rescue. Nothing about the predictions changed; only the file format was completed.
Describe the other view factually as *the evaluation released with TextureSAM*.
