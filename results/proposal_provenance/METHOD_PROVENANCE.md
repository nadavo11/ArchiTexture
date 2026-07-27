# Proposal-method provenance

Traceability for the six proposal-route methods. **Rule applied:** where the exact deployed
serialized artifact cannot be recovered, the row is marked *"verified output, incomplete
implementation provenance"* — the current source implementation is **not** substituted as the
deployed identity, and an exact question is opened.

See `method_provenance.csv` (per-method fields) and `missing_fields.csv` (open items).

## Recovered (functional behavior, from retained reconstructions — NOT the deployed bundles)
Reconstructions `results/canonical_method_rerun_2026_07_24/artifacts/*_swinb_matched.pkl` are
faithful for v3/v4; v6/v8 thresholds/decision surface diverge from deployed. They yield the
estimator class, feature dimension, and thresholds below (different hashes than deployed):

| stage | estimator | n_features | thresholds |
|---|---|---|---|
| v3 pair/merge | HistGradientBoostingClassifier | 10 | pair 0.49 (deployed 0.44–0.46) |
| v4 single selector | HistGradientBoostingClassifier | 16 | selector 0.30 (exact) |
| v6 coverage | HistGB clf + reg | 20 | selector 0.62, tau_cov/area 0.12 |
| v8 partition | HistGB clf + reg | 26 | selector 0.30, tau_cov 0.08, tau_area 0.03, sep 0.30 |
| rescue switch | LogisticRegression (`logreg_balanced`) | — | verified from deployment summary.json |

Training: PTD-only, **seed 1337**, no benchmark labels. Swin-B encoder hash
`b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c` (verified).

## Still missing (author input) — 7 fields
MIQ-01 deployed pair/merge bundle SHA · MIQ-02 bank generation config+checksum · MIQ-03 repair
dense generator/manifest · MIQ-04 rescue gain bundle · MIQ-05 deployed rescue sample count ·
MIQ-06 PTD encoder arch/ckpt · MIQ-07 single-selector bundle hash.

## Guidance for the writing agent
Describe only the **verified functional behavior** (estimator classes, feature dimensions,
thresholds, PTD-only seed-1337 training, direct evaluators) and the exact retained prediction
artifacts. Do NOT present reconstruction hashes/thresholds as the deployed serialized identity.
