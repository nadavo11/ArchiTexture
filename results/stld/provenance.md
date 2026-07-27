# STLD provenance & retain/remove

- Frozen predictions: **200 masks on disk**, 200 per-image rows.
- Recomputed all-200 mIoU from per-image = 0.6548 vs reported 0.6548 → matches: True.
- Generator, grouping learner, evaluator, image count, split (common-182): **Verified**.
- **BLOCKED:** exact encoder architecture + scene manifest (ptd_encoder_ckpt/bundle off-disk, MIQ-06).

## Decision: **RETAIN (as verified secondary result, note encoder-arch open)**
Retain criteria met: exact images known (200/common-182), evaluator known (direct-foreground), prediction source known (200 masks on disk), algorithm difference from RWTD documented (no repair stage). The single open item (encoder arch) is a disclosure gap, not a result gap; recorded as MIQ-06.
