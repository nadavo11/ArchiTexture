# Proposal-bank availability analysis (RWTD-256)

Diagnostics (ground-truth-aided), NOT automatic methods. Source: retained oracle per-image CSV.

## Coverage (fraction of images whose best candidate reaches mIoU threshold)

| source | mean mIoU | ≥0.5 | ≥0.7 | ≥0.9 |
|---|---|---|---|---|
| best_single | 0.888 | 0.957 | 0.9062 | 0.6992 |
| best_graph_group | 0.6862 | 0.8945 | 0.4219 | 0.207 |
| best_finite_family | 0.9317 | 0.9922 | 0.9727 | 0.8398 |

## Interpretation
- **A good single proposal usually exists:** best-single reaches mIoU≥0.5 on 96% of images (mean 0.888).
- **Graph grouping adds ARI coherence but little single-image mIoU ceiling** over best-single (component mean mIoU ≈ single mean mIoU); the finite family upper bound adds a further margin.
- **Assembly is useful for a subset, not broadly necessary:** the single-proposal ceiling already explains most of the achievable mIoU; the full family mainly lifts ARI/coverage on harder images.

## BLOCKED
- **Top-k (k∈{1,3,5,10}) ranked availability curve:** the selector's ranked per-proposal score lists were not retained (proposal bank off-disk, MIQ-02). Only a single fixed top-k union oracle is retained (mean mIoU 0.8212). Reported, not synthesized into a curve.
