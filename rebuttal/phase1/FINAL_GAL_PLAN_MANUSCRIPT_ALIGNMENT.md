# Final Gal-plan manuscript alignment

Date: 2026-08-12

Scope: writing-only integration against experiment-closure commit
`e77eeb3104c21698e83df765cbfeddbaef276a70`. No training, new experiment,
proposal-bank change, binary change, or push was performed.

## Scientific hierarchy retained

The WACV manuscript remains feature-first. Frozen-feature clustering on RWTD is the
primary diagnostic. Proposal analyses are separated into (1) GT-aided availability,
(2) automatic no-learning access, (3) automatic learned use, and (4) the operational
failure audit. Family-A and family-B values are not placed in one undifferentiated
ranking.

## Experiment and gate status

| Item | Final manuscript-alignment status |
| --- | --- |
| E1 proposal-bank decomposition | **COMPLETE** — matched-253, family A, exact 9,740-mask bank; rank-top-k, best single, fixed merge, prescribed finite family, threshold coverage, and coverage curve integrated. |
| E2 no-learning controls | **COMPLETE** — largest, medoid, texture homogeneity, spectral consensus, and agglomerative consensus integrated on the same bank/population/evaluator, with no RWTD tuning. |
| E2 logistic/MLP controls | **BLOCKED BY UNRECOVERABLE HISTORICAL TRAINING POPULATION** — no substitute supervision introduced. |
| E3 supervision scaling | **BLOCKED BY UNRECOVERABLE HISTORICAL TRAINING POPULATION** — intentionally not performed because the historical scene/pair population and splits cannot be reconstructed faithfully. |
| E4 cross-representation controls | **COMPLETE** — primary feature table and non-uniqueness interpretation retained. |
| E5 paired statistics | **COMPLETE** — paired bootstrap uncertainty retained for fixed per-image outputs. |
| E5 learned training-seed variance | **BLOCKED** — historical population and deployed training seed are unavailable; deterministic inference and bootstrap uncertainty are not relabeled as training variance. |
| E6 failure audit | **COMPLETE** — exact 204/44/5/1/2 full-256 taxonomy and scoped interpretation retained. |
| E8 proposal-source robustness | **COMPLETE** — frozen SAM2.1-large source-swap table retained with a narrow, tested-swap conclusion. |
| G2 | **PASS WITH DOCUMENTED DEVIATION**. |
| G3 | **PASS**. |
| G4 | **PASS**. |
| G5 | **PASS** — `python reproduce_main.py --config configs/wacv_main.yaml` passes 21/21. |
| G6 | **PASS**. |
| G7 | **PASS**. |
| G1 | **PENDING HUMAN VALIDATION** — two genuinely uninvolved readers must each score 5/5 using `GAL_PLAN_FIVE_MINUTE_READER_PACKET.md`. |

## Numerical audit

All inserted E1 values come from
`artifact/results/rwtd_galplan_e1_summary.json` (SHA-256
`920465be20c6138af12a094780192cd264510e8fd789a5a2cbe8e2abbd583e0e`),
population RWTD fixed matched-253, family-A partition-invariant per-image evaluator,
with ground truth used only after fixed candidate construction/ranking for selection and
scoring.

| Quantity | mIoU | ARI | mIoU >= 0.50 | >= 0.70 | >= 0.90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank top-1 singleton | 0.7559 | 0.4988 | 84.58% | 63.64% | 35.18% |
| Rank top-3 singleton | 0.8399 | 0.6776 | 92.89% | 81.42% | 53.75% |
| Rank top-5 singleton | 0.8716 | 0.7417 | 95.26% | 87.35% | 62.06% |
| Rank top-10 singleton | 0.8796 | 0.7642 | 95.65% | 88.54% | 64.43% |
| Best singleton | 0.8899 | 0.8101 | 96.05% | 90.91% | 70.36% |
| Fixed connected merge | 0.6871 | 0.2563 | 89.72% | 42.29% | 20.95% |
| Prescribed finite-family ceiling | 0.9197 | 0.8416 | 99.21% | 96.84% | 78.26% |

All E2 values come from
`artifact/results/rwtd_galplan_e2_no_learning_summary.csv` (SHA-256
`d9d390ac794224bcaeabc3bcc3bdbb1f9626edf0994f17243a5aabdab6f2ce9d`),
using the same matched-253 population, exact bank, and family-A evaluator, without RWTD
label tuning: largest 0.7559/0.4988, medoid 0.7406/0.5237, texture homogeneity
0.8045/0.7003, spectral consensus 0.7794/0.5927, and agglomerative consensus
0.7804/0.5867 mIoU/ARI.

## Reproducibility and presentation checks

- Analysis regeneration: **PASS, 21/21**.
- Exact deployed inference claim: **unchanged, 256/256 byte-identical predictions**.
- Historical retraining claim: **not made**.
- Five clean final LaTeX builds: **PASS**.
- Undefined references: **none**.
- Duplicate labels: **none**.
- `git diff --check`: **PASS**.
- Main-paper length: **7 pages**, with references beginning on page 8.
- Full PDF length: **14 pages** including references and supplement.
- Visual inspection: **PASS** for the title/abstract, feature-first overview, primary
  feature table, E1/E2/automatic proposal tables, failure figure, limitations, and E1
  supplementary coverage curve.
- G1 remains the only open gate.
