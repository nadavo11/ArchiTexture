# Official RWTD results — writer sheet

Everything current, nothing historical. If a number is not on this sheet, do not put it in the paper.

## Evaluator paragraph — use verbatim

> All RWTD results are scored by a single evaluator on the same 253 images and 506 annotated regions.
> Each region is compared against every predicted mask that overlaps it, and the region's score is the
> mean IoU and mean adjusted Rand index over those masks. Methods that define a binary partition are
> scored using both their predicted region and its complement; regions without an eligible prediction
> receive zero.

## Supervision distinction — use verbatim

> Analyses differ only in whether ground truth is used to construct the prediction: the frozen-feature
> diagnostic and the automatic methods use none, while the availability ceilings use ground truth to
> select a candidate and are therefore reported as ceilings rather than methods.

## 1. Frozen-feature headline — state on ARI

| Representation | ARI | mIoU |
| --- | ---: | ---: |
| **SAM2.1-small** | **0.8100** | 0.4676 |
| DINOv3-ViT-S/16 | 0.7632 | 0.4734 |
| SAM2.1-large | 0.7255 | 0.4482 |
| Mask2Former-Swin-S | 0.7109 | 0.4511 |
| DINOv2-small | 0.5525 | 0.4752 |
| CLIP ViT-B/32 | 0.4836 | 0.4302 |
| RGB/Lab/Gabor | 0.4037 | 0.3892 |
| Random features | **0.0003** | 0.3234 |

**Lead on ARI.** Under this evaluator the mIoU column compresses into 0.32–0.48 for every method, so
the random control does not separate on mIoU and the ordering flips. "SAM2.1-small is strongest" is
true on ARI and **false on mIoU**. If you print the mIoU column, add: *the per-region rule scores a
partition against both of its regions, which compresses mIoU for all partition methods.*

## 2. Proposal availability headline — ground-truth-aided ceilings

| Ceiling | mIoU | ARI |
| --- | ---: | ---: |
| Best single proposal | 0.5178 | 0.8101 |
| Best finite-family candidate | 0.5137 | 0.8609 |
| Best top-k union | 0.5004 | 0.6996 |
| Best repair candidate | 0.4909 | 0.7432 |
| Best grouped candidate | 0.3490 | 0.2563 |

Always label these ceilings. Ground truth selects the candidate; they are not methods.

Availability-to-use gap, both under the official evaluator:
**best single proposal 0.5178 mIoU / 0.8101 ARI vs the automatic pipeline 0.4935 / 0.6842.**

## 3. Automatic methods

| Method | Scored regions | mIoU | ARI |
| --- | ---: | ---: | ---: |
| **Learned grouping with safe repair** | 506/506 | **0.4935** | **0.6842** |
| Learned grouping, no repair | 506/506 | 0.4905 | 0.6611 |
| Learned one-proposal selector | 506/506 | 0.4837 | 0.5448 |
| Medoid single proposal | 506/506 | 0.4701 | 0.5214 |
| TextureSAM public checkpoint | 493/506 | 0.4564 | 0.6005 |
| Spectral bipartition | 506/506 | 0.4309 | 0.5933 |
| Greedy similarity merge | 506/506 | 0.4287 | 0.5224 |
| Agglomerative grouping | 506/506 | 0.4268 | 0.5902 |
| Affinity-threshold connected components | 506/506 | 0.3527 | 0.3128 |
| Default SAM2.1-small | 506/506 | 0.1630 | 0.2206 |

## 4. Paired result vs TextureSAM

Seed 0, 20,000 draws, unit = annotated region.

| Metric | Full 506 regions | Shared 493 regions |
| --- | --- | --- |
| mIoU | +0.0371, CI [+0.0117, +0.0627], p = 0.005 | +0.0151, CI [−0.0082, +0.0389], **p = 0.21** |
| ARI | +0.0837, CI [+0.0544, +0.1129], p < 0.001 | +0.0655, CI [+0.0370, +0.0940], p < 0.001 |

**The ARI advantage survives restriction to shared regions. The mIoU advantage does not** — about
59% of it comes from the 13 regions the comparator leaves empty. Lead on ARI; if you state the mIoU
difference, attach the shared-region figure.

## 5. Repair result

| Metric | Repair − no repair | 95% CI | p | Supported |
| --- | ---: | --- | ---: | --- |
| mIoU | +0.0031 | [−0.0024, +0.0085] | 0.28 | **No** |
| ARI | +0.0231 | [+0.0092, +0.0382] | 0.002 | Yes |

Safe repair improves ARI. **It does not produce a supported mIoU improvement.**

## 6. Values that must never be used again

| Value | Why |
| --- | --- |
| `0.8901` / `0.8899` / `0.7682` / `0.7642` / `0.6804` | Superseded — old per-image mIoU convention |
| `0.9317` / `0.8880` / `0.6862` | Superseded — same |
| `0.4645 / 0.7013`, `0.4684 / 0.6163`, `0.4611 / 0.6966` | Historical released-evaluator reproduction; appendix only, clearly labelled |
| `+0.0184 / +0.0212` repair gain | Superseded; official is +0.0031 (n.s.) / +0.0231 |
| `+0.0995` ARI gain vs TextureSAM | Superseded; official is +0.0837 |
| `0.8045` / `0.7003` / `0.0854` / `0.9197` / `0.8416` / `0.4700` / `0.6200` | **Unsupported — no artifact produces them** |
| "Family A", "Family B", "common-253", "fixed-253", "canonical-256", "official no-aggregation evaluator" | Retired vocabulary; there is one evaluator and one population |

**ARI values that did not change and remain correct:** `0.8100` (SAM2.1-small), `0.8101` (best single
proposal), `0.6842` (automatic pipeline), `0.1630 / 0.2206` (default SAM), and every other
frozen-feature ARI in §1.

## 7. Sentence you must still not write

> ~~All analyses in the paper measure the same thing.~~

They share a scoring function; they answer different questions. Use the supervision paragraph above.
