# Unified RWTD evaluation — writer handoff

## A. Verdict

**Can all automatic RWTD methods now be evaluated identically? — YES.**

All ten automatic methods are scored on the same 253 images, the same 506 annotated regions, the same
per-region scoring rule, and the same denominator. Verified: every method produces exactly 506 scored
regions.

**Can all RWTD analyses in the paper use exactly the same evaluator? — NO**, and it would be wrong to
force it. See §E.

**Read §D before writing anything.** The correction removes the paper's headline ARI claim against
TextureSAM. That is the honest consequence and I recommend adopting it anyway — see §H.

---

## B. Exact evaluator definition

> **Fixed-denominator RWTD evaluation.** We score every method with the per-region rule released
> alongside TextureSAM: each annotated region is compared against every predicted mask that overlaps
> it, and the region's score is the mean IoU (and mean adjusted Rand index) over those masks. The
> released implementation averages only over regions a method happens to cover, so its denominator
> depends on the method; on the same 253 images it divides one system by 493 regions and another by
> 426. We keep the per-region rule exactly as released and change only the denominator: all 253
> images and all 506 annotated regions enter every method's average, and a region for which a method
> produces no overlapping mask contributes zero. No matching, aggregation, or candidate-selection rule
> is introduced. Where a method covers every region the two evaluations coincide exactly.

Implementation: `scripts/eval_rwtd_fixed_denominator.py`, which calls the released
`eval_no_agg_masks` module directly and reads per-region scores out of its own results dictionary.

---

## C. Final automatic comparison table

253 images, 506 annotated regions, fixed denominator.

| Method | Eligible regions | mIoU | ARI |
| --- | ---: | ---: | ---: |
| Default SAM2.1-small | 506 / 506 | 0.1630 | 0.2206 |
| **TextureSAM public checkpoint** | 493 / 506 | **0.4564** | **0.6005** |
| Affinity-threshold connected components | 501 / 506 | 0.4618 | 0.3059 |
| Agglomerative grouping | 496 / 506 | 0.4268 | 0.5781 |
| Learned grouping with safe repair | 426 / 506 | 0.3910 | 0.5904 |
| Learned grouping, no repair | 422 / 506 | 0.3801 | 0.5681 |
| Medoid single proposal | 422 / 506 | 0.3897 | 0.4243 |
| Learned one-proposal selector | 399 / 506 | 0.3558 | 0.4417 |

Full ten-method table, six decimals, and the reconciliation against the released evaluator:
`artifact/results/rwtd_unified_fixed_denominator.md` / `.csv`.

---

## D. Paired comparison against TextureSAM

Over all 506 regions, seed 0, 20,000 bootstrap resamples and 20,000 permutations:

| Metric | Mean diff (ours − TextureSAM) | 95% CI | p | W / T / L |
| --- | ---: | --- | ---: | --- |
| mIoU | **−0.0653** | [−0.1045, −0.0268] | **0.001** | 245 / 13 / 248 |
| ARI | −0.0100 | [−0.0444, +0.0233] | 0.575 | 324 / 13 / 169 |

### Exact paper-safe statement

> Under the fixed-denominator evaluation, the public TextureSAM checkpoint reaches 0.4564 mIoU /
> 0.6005 ARI and our learned readout reaches 0.3910 / 0.5904 on the same 253 images and 506 regions.
> The paired mIoU difference is −0.0653 (95% CI [−0.1045, −0.0268], p = 0.001) and the paired ARI
> difference is −0.0100 (95% CI [−0.0444, +0.0233], p = 0.58). We therefore do not claim an advantage
> over TextureSAM on either metric under this evaluation.

**The ARI advantage previously reported (+0.0995) does not survive the denominator correction.** It
was substantially an artifact of our method's uncovered regions being removed from its own average.
This must be stated, not elided.

Two further facts the table now makes visible: **agglomerative grouping and affinity-threshold
connected components outscore our learned readout on mIoU**, and safe repair remains a small positive
increment over the unrepaired core (+0.0109 mIoU, +0.0223 ARI).

---

## E. What remains diagnostic

| Analysis | Can use the unified evaluator unchanged? | Why / why not |
| --- | --- | --- |
| Frozen-feature clustering diagnostic | **NO — scientifically different output semantics** | It emits a complete two-region partition of every pixel, never a mask set. Scoring it per region against overlapping masks would require first deciding which cluster is a "mask" and how the complement is serialized — a new rule. It is also a representation probe, not an automatic segmenter, and belongs to a different claim. |
| Best-single-proposal availability | **NO — uses ground truth to select** | Ground truth chooses the candidate, so it is a ceiling, not a method. It also lives on the full 256-image population with a per-image partition-invariant metric. Re-scoring it here would put an oracle in an automatic-methods table. |
| Restricted candidate-family availability | **NO — same reason** | Ground-truth-selected best member of a fixed ~52-candidate family. Ceiling, not method. |
| Automatic proposal controls / grouping baselines | **YES — already done** | Medoid, agglomerative, spectral, greedy, and affinity-CC exports exist and are in the table above. |
| Failure audit | **NO — different unit and purpose** | It classifies *images* into failure categories using a per-image partition score and a precedence chain, not per-region scores. There is no region-level analogue of a category label. |

None of these was contorted to fit one metric. Three are genuinely different measurement objects.

---

## F. Exact sentence the paper may use

This sentence is **fully correct** and may be used:

> All automatic methods are evaluated on the same 253 RWTD images and 506 annotated regions using the
> same per-region scoring rule; regions without an eligible prediction receive zero.

Optional companion, also correct:

> Where a method produces an overlapping mask for every region, this evaluation coincides exactly with
> the one released alongside TextureSAM.

---

## G. What the paper must not say

- **Do not say "all analyses in the paper use the same evaluator."** False. The frozen-feature
  diagnostic, both availability ceilings, and the failure audit use a per-image partition-invariant
  measure on a different population. Scope the claim to *automatic methods*.
- **Do not claim any advantage over TextureSAM** under this evaluation — not on mIoU (significantly
  worse) and not on ARI (indistinguishable from zero).
- **Do not carry over the +0.0995 ARI figure** as a current claim. It belongs only to the released
  evaluator's method-dependent denominator and must be labelled as such if retained at all.
- **Do not present the fixed-denominator and released numbers as alternative estimates of the same
  quantity.** They differ by a known factor, `released × (regions_scored / 506)`.
- **Do not call the new evaluation "official", "canonical", "Family C", or "our evaluator."** Call it
  *fixed-denominator RWTD evaluation*, and describe the other as *the evaluation released with
  TextureSAM*.
- **Do not delete the released-evaluator numbers.** Keep Default SAM 0.1630 / 0.2206, TextureSAM
  0.4684 / 0.6163, ours 0.4645 / 0.7013 as reproduced values under the released evaluator with
  method-dependent region coverage.

---

## H. Recommendation

**USE UNIFIED FIXED-DENOMINATOR EVALUATION AS THE PRIMARY AUTOMATIC COMPARISON**, and move the
released evaluator's aggregates to the appendix as prior-work reproduction.

This recommendation is made on fairness and interpretability, and it goes **against** our numbers: it
converts a reported ARI win into a null result and a near-tie on mIoU into a significant loss. The
released rule rewards a method for emitting one clean mask and never touching the second region,
because the untouched region leaves its own denominator. That is not a segmentation property, and a
reviewer who notices it will not accept the current comparison.

The paper is stronger reporting a fair null than an unfair win. The frozen-feature clustering result
is the primary contribution and is untouched by any of this.

### One open confound the writer should know about

Our method's real output is a binary *partition*, but the saved export contains only the foreground
mask. The complement is well defined and never serialized, so the second region is structurally
unscorable — which accounts for some unknown share of the 80 missing regions. I did not re-export
complements, because that modifies saved predictions and was out of scope.

It is the cheapest decisive follow-up available: re-serialize each partition as its two regions and
re-run the same evaluator. That is faithful serialization, not a new decision rule. **Until it is run,
treat the fixed-denominator numbers for all seven one-mask-per-image methods as a lower bound** — and
note the caveat does not apply to default SAM or TextureSAM, so it biases exactly the comparison in
§D. If you want that resolved before freezing, request it explicitly.
