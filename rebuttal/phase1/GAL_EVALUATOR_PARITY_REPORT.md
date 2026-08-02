# GAL RECOVERY — EVALUATOR PARITY REPORT

Resolves the long-standing 0.46 / 0.64 / 0.76 / 0.84 / 0.88 confusion. Grounded in Gal's
`EVALUATOR_PARITY_REPORT.md` + `DEPLOYED_PIPELINE_REPORT.md` and cross-checked against paper §05
and our own prior campaign artifacts.

## Two non-interchangeable metric families
| family | source | field names | reports |
|---|---|---|---|
| **A. Partition-invariant (internal)** | project Stage-A / acute `summary.json` (`texturesam_v2.metrics.rwtd_invariant_metrics`) | `v2_miou`, `v2_ari`, `acute_miou`, `acute_ari`, aliased `v9_miou/v9_ari` | per-image permutation-invariant foreground mIoU / ARI |
| **B. Official no-aggregation (imported)** | `official_eval_*.json` (imported upstream evaluator) | `overall_average_iou`, `overall_average_rand_index`, `num_gt_instances_evaluated` | region-level no-agg IoU / Rand |

## The numbers, correctly labeled
| value | family | meaning |
|---|---|---|
| **0.7458** | A | Stage-A Swin-B **core** partition-invariant mIoU (= aliased `v9_miou`) |
| 0.6592 | A | Stage-A core partition-invariant ARI |
| **0.7642** | A | **final deployed** (core + 21-image acute repair) partition-invariant mIoU |
| 0.6804 | A | final deployed partition-invariant ARI |
| **0.4543** | B | official no-agg IoU of the **same** Stage-A predictions, full-256 |
| 0.4558 | B | official no-agg IoU, common-253 |

**Key equality (Gal, hash-proven):** `margin_guard_sweep_swin256/margin_0p0/summary.json` is
byte-identical to `encoder_stageA_timm_full256/swinb_pre_ring/summary.json`
(sha `18be17ac…`). Therefore the release audit's `v9_*` fields are **the Stage-A core metrics under
an alias**, not a separate strict-v9 result.

## Valid vs invalid comparisons
**Invalid without conversion (cross-family):**
- `0.7458` (A) vs `0.4543` (B) — same predictions, different evaluators.
- `0.7642` (A) vs `0.4543` (B).
- any `acute_*`/`v2_*` mIoU/ARI vs official `overall_average_iou`/`overall_average_rand_index`.

**Valid (same-family):**
- Stage-A internal vs acute internal: `v2_miou` vs `acute_miou` (0.7458 → 0.7642, +0.0184 from the 21-image repair).
- Stage-A official vs acute official: `overall_average_iou` vs `overall_average_iou`.
- archived mask vs archived mask, per image.
- archived vs sandbox rerun **within one family**.

## Bearing on our prior campaign
Our earlier Path-B "deployed 0.764" and oracle/baseline figures (largest 0.841, oracle 0.876) were
**family-A partition-invariant** — so the *family* was consistent. What was **not** consistent was
the *pipeline* generating 0.764: it is the frozen Stage-A core + 21-image acute rescue (family A),
**not** a from-scratch grouping learner. That mismatch — not an evaluator error — is the substance
of `GAL_RECOVERY_SCIENTIFIC_DISCREPANCIES.md`.

## Parity status
- Internal-family parity: Gal reports byte-identical `smoke448` + `smoke10` reruns (attested; not
  independently re-run here — binaries withheld).
- Official-export parity: recoverable from retained `official_eval_*.json`.
- **Rule going into the paper:** never place a family-A number next to a family-B number without
  stating the conversion. The headline deployed RWTD number is **family-A partition-invariant 0.7642 mIoU**.
