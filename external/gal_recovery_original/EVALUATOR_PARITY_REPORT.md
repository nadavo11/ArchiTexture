# Evaluator Parity Report

## Metric Families

### Partition-invariant internal summaries

These come from retained Stage-A / acute summary JSON files and compare predicted partitions to RWTD labels under the project’s internal foreground-partition metric family.

- Stage-A core: `v2_miou`, `v2_ari`
- Acute final: `acute_miou`, `acute_ari`
- Core alias in the acute release summary: `v9_miou`, `v9_ari`

Examples:

- `0.7457527132045461` = Stage-A / core alias partition-invariant mIoU
- `0.6591690477302248` = Stage-A / core alias partition-invariant ARI
- `0.7641839986254058` = final acute partition-invariant mIoU
- `0.6803762499073318` = final acute partition-invariant ARI

### Official imported no-aggregation export metrics

These come from `official_eval_*.json` produced by the imported official evaluator path.

- `overall_average_iou`
- `overall_average_rand_index`
- `num_gt_instances_evaluated`

Examples:

- `0.45426016312202716` = Stage-A official no-aggregation IoU on full-256
- `0.4557919994314633` = Stage-A official no-aggregation IoU on common-253

## Proven Equalities

- `margin_guard_sweep_swin256/margin_0p0/summary.json` and `encoder_stageA_timm_full256/swinb_pre_ring/summary.json` are byte-identical.
- Therefore the `v9_*` numbers inside `release_swinb_full256_audit/texturesam2_acute_learned_rescue/summary.json` are actually the retained Stage-A Swin-B core metrics.

## Invalid Historical Comparisons

These comparisons are invalid without conversion because they cross metric families:

- `0.7457527132045461` vs `0.45426016312202716`
- `0.7641839986254058` vs `0.45426016312202716`
- any `acute_*` or `v2_*` summary metric vs official `overall_average_iou`
- any partition-invariant ARI vs official no-aggregation rand index

## Valid Comparisons

- Stage-A internal vs acute internal:
  - `v2_miou` vs `acute_miou`
  - `v2_ari` vs `acute_ari`
- Stage-A official export vs acute official export:
  - `overall_average_iou` vs `overall_average_iou`
  - `overall_average_rand_index` vs `overall_average_rand_index`
- Archived core mask vs archived final mask on a per-image basis
- Archived outputs vs sandbox reruns using the same metric family

## Current Parity Conclusion

- Internal chain parity is established for the recovered acute pipeline on `smoke448` and `smoke10`.
- Official-export parity is recoverable from the retained `official_eval_*.json` files.
- Any comparison that mixes internal summary metrics with official imported evaluator metrics must be treated as invalid.
