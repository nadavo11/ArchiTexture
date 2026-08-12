# Five-minute reader packet: what this paper tests

## Read this page only

The task is **binary texture partitioning**: divide an image into two regions according to texture, not object identity. RWTD is the primary natural-image benchmark. Its two region labels are interchangeable, so the primary diagnostic evaluator chooses the better of a prediction and its complement independently for each image. The main matched population contains the same 253 RWTD images for every frozen-feature comparison. Per-image partition-invariant mIoU and ARI are reported; paired bootstrap intervals compare methods on identical images.

The paper asks where useful evidence survives when a default segmentation output misses a texture boundary. It separates two evidence spaces:

1. **Frozen features.** A deterministic, training-free two-cluster readout is applied to aligned frozen features. The backbone is never fine-tuned. SAM2.1-small, SAM2.1-large, DINOv2, DINOv3, CLIP, Mask2Former, handcrafted features, and seeded random features use the same fixed-253 membership, clustering rule, and evaluator.
2. **Frozen proposal bank.** The exact deployed bank contains 9,740 masks for all 256 RWTD images. Ground truth is used only after candidate construction to measure best-available single proposals, fixed merge candidates, and finite-family ceilings. These are diagnostic oracles, not deployable methods. Automatic no-learning selectors and the recovered deployed learned readout are evaluated separately.

RWTD labels are **evaluation-only**. The recovered automatic proposal readout was trained historically with generated supervision outside RWTD. The exact serialized deployment is checksum-verified and its inference is independently reproducible, but the original Stage-A/repair training scene and pair manifests and deployed seed were not recovered. The artifact therefore claims exact inference reproducibility, not exact historical retraining reproducibility. No replacement training population is synthesized.

The main frozen-feature result is 0.8901 mIoU / 0.8100 ARI for SAM2.1-small on matched-253. DINOv3 and Mask2Former also recover substantial structure, while random features collapse. The supported claim is therefore that texture organization is accessible in several strong frozen representations—not that it is unique to SAM.

The proposal analysis locates the remaining loss. On matched-253, the exact bank's best single proposal reaches 0.8899 mIoU; a fixed texture-homogeneity selector reaches 0.8045 without learning; and the recovered full deployed pipeline reaches 0.7642 / 0.6804 on its separately labeled full-256 diagnostic population. The oracle/readout gap shows that useful candidates frequently exist before automatic selection and grouping. It does not turn the oracle into an algorithm or prove universal superiority of the deployed stack.

Two evaluator families must not be mixed. **Family A** is the per-image label-symmetric diagnostic used for feature recovery, proposal availability, repair statistics, and failure analysis. **Family B** is the official no-aggregation region-level evaluator used only for public TextureSAM comparisons. Tables state both evaluator and population.

The release entry point `python reproduce_main.py --config configs/wacv_main.yaml` regenerates the main released analyses from frozen predictions/results. A separate checksum-validated command executes the recovered deployed RWTD pipeline. Neither command retrains the historical models.

## Five comprehension questions

1. What is the primary task, population, and label-symmetry rule?
2. What is held fixed in the cross-representation feature comparison, and what conclusion does the random control support?
3. Where does supervision enter the automatic proposal readout, and are RWTD labels used for training or tuning?
4. Why are best-proposal and finite-family oracle results diagnostics rather than deployable methods?
5. What does the release reproduce exactly, and what historical process does it explicitly not claim to reproduce?

## Independent-reader sign-off (required for G1)

| Reader | Uninvolved with project? | Five minutes only? | 5/5 correct? | Date | Notes |
| --- | --- | --- | --- | --- | --- |
| Reader 1 |  |  |  |  |  |
| Reader 2 |  |  |  |  |  |

G1 remains **PENDING HUMAN VALIDATION** until both rows are completed by genuinely uninvolved readers.
