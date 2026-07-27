# REBUTTAL CONTROL CENTER — V4

Date: 2026-07-27 · Branch: `rebuttal/algorithm-variant-audit`
Single source of truth for V4 experimental + provenance status. Detail in
`SECTION_1_REBUTTAL_MANIFEST.md`; open author questions in `MISSING_INFORMATION_QUESTIONS.md`.

Status vocabulary: **Verified / Failed / Blocked / Rerun required / Author input required.**
Rule: never "Verified" unless the number **and** its implementation are traceable.

## Priority status board

| # | Priority | Status | One-line result |
|---|---|---|---|
| P1 | Additional frozen segmentation control | **Verified** | Mask2Former pixel-decoder features, fixed-253 = 0.8223/0.7109 (below SAM2.1-small) |
| P2 | Statistical support (CIs, effect sizes) | **Verified** | all 8 FEATURE gaps sig at 95%; repair NOT sig>simple/agglo grouping on mIoU (SF-02); ARI edge sig; oracle gap +0.168 mIoU |
| P2b | Learned-method seed variance | **Blocked** | no seed-specific runs on disk; variance NOT synthesized |
| P3 | Proposal-method provenance | **Partial** | classes/feature-schemas/thresholds recovered; deployed bundles Blocked (MIQ-01..07) |
| P4 | RWTD operational failure audit | **Verified** | canonical (Exp6): 79.7% success / commitment 17.2% / absence 0.8%. V4-P4 variant (stricter success = mIoU AND coherent-side) = 76.2%/19.5% — see FINAL_WRITER_EVIDENCE_PACKET §2 |
| P5 | STLD | **Partial** | generator/grouping/evaluator Verified; encoder+manifest Blocked (MIQ-06) |
| P5 | ADE20K refined crops | **Removed (recommended)** | conflicting manifests, not-in-paper → withhold quantitative result |
| P5 | ControlNet / DeTexture | **Verified (supplementary)** | retained claims only |
| P6 | One-command validation | **Verified** | `python scripts/v4_validate.py` → 16/16 |

## Key scientific findings (V4)
1. **Frozen-feature diagnostic generalizes across segmentation-oriented reps.** Adding
   Mask2Former (segmentation specialist) and DINOv3 leaves the ordering intact: strong frozen
   reps recover the texture partition, random collapses (ARI 0.0003). SAM2.1-small remains top
   but the claim is *diagnostic*, not SAM-uniqueness.
2. **Error is commitment, not evidence absence.** Paired: bank upper bound − final = +0.168
   mIoU [+0.134, +0.202]; single-proposal oracle − final = +0.124. Operational audit: only
   0.8% of images have no suitable proposal; 19.5% had a suitable single proposal that was not
   selected.
3. **Bigger ≠ better under the probe.** SAM2.1-large (0.8353) < SAM2.1-small (0.8901).

## Failed / contradictory controls
- None failed scientifically. One control is **Blocked** (seed variance — no artifacts).
- Reconstruction v6/v8 thresholds/decision surface diverge from deployed (documented; not used
  as deployed identity).

## What is still missing (author input)
MIQ-01 deployed pair/merge bundle · MIQ-02 proposal-bank generation + checksum · MIQ-03 repair
generator/manifest · MIQ-04 rescue gain bundle · MIQ-05 rescue sample count · MIQ-06 STLD
encoder + manifest · MIQ-07 single-selector bundle · MIQ-08 CAID artifacts · MIQ-09 default-SAM
253 viz · MIQ-10 ADE20K reconciliation (→ remove).

## Final experiment campaign (2026-07-27) — closure board
Full detail: `FINAL_EXPERIMENT_CLOSURE_REPORT.md`; flags: `SCIENTIFIC_FLAGS.md`.

| Exp | Status | Result |
|---|---|---|
| 1 second seg control (Mask2Former) | **Verified** | 0.8223/0.7109, LOWER vs SAM-s (valid) |
| 2 paired statistics | **Verified** | features all sig; **repair NOT sig>simple grouping on mIoU** (SF-02); ARI edge sig |
| 3 supervision scaling | **Blocked** | bank/encoder/bundle off-disk; no variance synthesized (SF-03/04) |
| 4 proposal availability | **Partial** | good single exists 95.7%; k-curve Blocked (SF-06) |
| 5 baseline suite | **Partial** | 5 no-learning built; F1/2/3/5/6 Blocked (SF-05) |
| 6 operational audit | **Verified** | 79.7% success; commitment error 17.2%; absence 0.8% |
| 7 STLD | **Verified→RETAIN** | recompute matches; encoder-arch Blocked (SF-08) |
| 8 ADE20K | **REMOVE (quant)** | populations irreconcilable (SF-07) |
| J provenance | **Partial** | functional recovered; deployed bundles Blocked |
| K one-command | **Verified** | `reproduce_main.py` → PASS 18/18 |

New scientific flags: SF-01..SF-09. New author-input items: none beyond MIQ-01..MIQ-10.

## One-command reproduction
```
python reproduce_main.py --config configs/wacv_main.yaml   # PASS 18/18 → artifact/REPRODUCTION_REPORT.md
python scripts/campaign/final_campaign.py all              # regenerate results/ (exp1,2,4,5,6,7,8)
python scripts/v4_validate.py     # 16/16 → outputs/rebuttal/v4_validation/reproducibility_report.md
```
Regenerate individual pieces:
```
python scripts/feature_clustering/run_fixed253_feature_controls.py --sources sam2.1-small dinov2 clip rgb-lab-gabor random
python scripts/feature_clustering/run_fixed253_feature_controls.py --sources dinov3 --output-dir outputs/rebuttal/feature_probe_controls_rwtd_fixed253_dinov3
python scripts/feature_clustering/run_fixed253_feature_controls.py --sources sam2.1-large --output-dir outputs/rebuttal/feature_probe_controls_rwtd_fixed253_addamodel
python scripts/feature_clustering/run_fixed253_feature_controls.py --sources mask2former --output-dir outputs/rebuttal/feature_probe_controls_rwtd_fixed253_mask2former
python scripts/v4_paired_stats.py
python scripts/v4_operational_audit.py
```
