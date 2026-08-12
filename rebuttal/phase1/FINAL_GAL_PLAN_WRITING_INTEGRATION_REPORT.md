# Final Gal-plan writing integration report

Date: 2026-08-12

Authoritative experiment closure: `e77eeb3104c21698e83df765cbfeddbaef276a70`

Integration commit: **PENDING AT REPORT GENERATION**

## 1. E1 manuscript changes

The proposal-availability section now reports the complete matched-253, family-A E1
decomposition over the exact 9,740-mask bank. It defines immutable area ranking, top-k as
the best singleton among the first k ranked candidates (not a union), best-single search,
the fixed connected-merge configuration, and the prescribed finite family. It states
exactly when ground truth is consulted and labels every E1 row as a diagnostic ceiling,
not an automatic prediction.

The paper includes top-1/top-3/top-5/top-10 mIoU values 0.7559/0.8399/0.8716/0.8796,
best-single 0.8899, finite-family 0.9197, and all corresponding ARI and threshold-coverage
values from `artifact/results/rwtd_galplan_e1_summary.json`.

## 2. E2 manuscript changes

A separate matched-253 family-A table transparently reports all five no-learning controls:
largest proposal 0.7559/0.4988, medoid proposal 0.7406/0.5237, texture homogeneity
0.8045/0.7003, spectral consensus 0.7794/0.5927, and agglomerative consensus
0.7804/0.5867 mIoU/ARI. The text highlights texture homogeneity without claiming that it
is a learned or GT-aided method.

## 3. Evaluator and population separation

E1 and E2 share the exact bank, matched-253 population, and family-A evaluator, so their
availability-to-simple-use gap is directly interpretable. The deployed full-256 family-A
score and the matched-253 family-B cross-method table remain explicitly separate. No table
mixes incompatible scales into one ranking.

## 4. E3 wording

The manuscript states that supervision scaling was intentionally not performed because it
would require replacing the unrecoverable historical scene/pair population and splits with
newly generated supervision. No substitute learning curve was added.

## 5. E5 wording

The paper distinguishes deterministic byte-identical inference, paired bootstrap sampling
uncertainty over retained outputs, and unavailable historical training-seed variance. The
latter is omitted because the historical population and deployed training seed were not
archived.

## 6. Proposal narrative changes

The proposal narrative now follows availability -> fixed no-learning access -> learned
automatic use -> residual failure. It concludes that the bank contains stronger candidate
support than fixed automatic readouts exploit, exposing an availability-to-use gap and
selection/assembly bottleneck without comparing a GT-aided ceiling to a deployable score as
though they were peer systems.

## 7. Table changes

- Table 1 remains the prominent primary frozen-feature result.
- Table 2 is the final E1 GT-aided matched-253 decomposition with mIoU, ARI, and three
  coverage thresholds.
- Table 3 is the new E2 no-learning matched-253 family-A block.
- Table 4 remains the separate matched-253 family-B automatic-method comparison.
- The E8 frozen proposal-source swap remains supplementary and is interpreted narrowly.
- STLD common-182 remains the matched headline; all-200 remains method-only supplementary.

No previously verified scientific number was changed. New E1/E2 closure values were added,
and the stale proposal-first source in this closure checkout was aligned to the current
canonical feature-first WACV manuscript before integration.

## 8. Figure changes

The completed E1 coverage PDF was added to the supplement and captioned as a matched-253,
family-A, GT-aided diagnostic. The feature-control and operational-failure figures remain in
the main paper. No new conceptual schematic was introduced.

## 9. Abstract changes

The abstract remains feature-first and retains the primary 0.8901 mIoU / 0.8100 ARI RWTD
feature result. It includes only one E1 statistic, best-single mIoU 0.8899 on matched-253,
then separates automatic no-learning and learned use. It retains the 256/256 byte-identical
inference-reproduction claim.

## 10. Limitations changes

Limitations now explicitly cover diagnostic feature clustering, GT-aided E1 status,
generated supervision for the automatic learned readout, unrecoverable historical
scene/pair manifests and training seed, intentionally omitted supervision scaling and
logistic/MLP controls, unavailable learned training-seed variance, non-uniqueness to SAM,
and secondary synthetic routes. Solved deployed-inference reproducibility is not presented
as a limitation.

## 11. Reproducibility changes

Both reproducibility passages now state that
`python reproduce_main.py --config configs/wacv_main.yaml` passes 21/21 checks. Exact
deployed inference remains separately established at 256/256 byte-identical retained RWTD
predictions. Exact historical retraining is not claimed.

## 12. Checklist changes

Checklist answers are unchanged. The analysis-check count was updated from 18/18 to 21/21.
Reproducibility remains Yes with the exact historical retraining caveat; access,
implementation settings, and compute reporting remain Yes.

## 13. Stale-claim scan

The compiled manuscript-facing sources were scanned for:

`supervision scaling completed`, `three training seeds`, `historical training reproduced`,
`missing deployed binaries`, `independent inference pending`, `proposal bank unavailable`,
`archived outputs only`, `not reproducible`, `reconstructed learner`, `failed reproduction`,
`B_mid`, `SF-10`, and stale 18/18 reproduction wording.

Result: **no matches** after integration. Forensic/internal history was not rewritten.

## 14. Numerical audit

| Inserted value(s) | Source | Population/evaluator | Interpretation |
| --- | --- | --- | --- |
| 0.7559, 0.8399, 0.8716, 0.8796 | `artifact/results/rwtd_galplan_e1_summary.json` | matched-253, family A | GT-aided rank-top-k singleton availability |
| 0.8899 | same | matched-253, family A | GT-aided best singleton in the full bank |
| 0.9197 | same | matched-253, family A | GT-aided prescribed finite-family ceiling |
| all E1 ARI/coverage values | same | matched-253, family A | diagnostic partition quality and threshold coverage |
| 0.8045 / 0.7003 | `artifact/results/rwtd_galplan_e2_no_learning_summary.csv` | matched-253, family A | automatic texture-homogeneity rule, no RWTD tuning |
| remaining four E2 rows | same | matched-253, family A | automatic fixed rules, no RWTD tuning |

Source hashes and the complete rounded-value table are recorded in
`FINAL_GAL_PLAN_MANUSCRIPT_ALIGNMENT.md`.

## 15. Build result

Five clean final Tectonic builds passed. `git diff --check` passed. The final logs contain no
undefined citations/references or multiply defined labels. The compiled PDF was visually
inspected at the title/abstract, feature overview/table, E1/E2 tables, automatic table,
failure figure, limitations, and supplementary E1 curve; no clipping or layout defect was
found.

## 16. Page count

- Main paper: **7 pages**.
- References begin: **page 8**.
- Complete PDF including references and supplement: **14 pages**.

## 17. Exact files changed

Manuscript source and output:

- `paper/main.tex`
- `paper/abstract.tex`
- `paper/appendix.tex`
- `paper/refs.bib`
- `paper/checklist.tex`
- `paper/wacv.sty`
- `paper/ieeenat_fullname.bst`
- `paper/main.pdf`
- `paper/sections/01_intro.tex`
- `paper/sections/02_related_work.tex`
- `paper/sections/03_problem_formulation.tex`
- `paper/sections/04_feature_space_recovery.tex`
- `paper/sections/05_proposal_availability.tex`
- `paper/sections/05_proposal_space_recovery.tex`
- `paper/sections/06_datasets_and_protocol.tex`
- `paper/sections/07_results.tex`
- `paper/sections/08_discussion_limitations.tex`
- `paper/sections/09_broader_impact_or_repro.tex`
- `paper/tables/asset_licenses.tex`
- `paper/tables/feature_parity.tex`
- `paper/tables/proposal_results.tex`
- `paper/tables/proposal_no_learning.tex`
- `paper/tables/proposal_ablation.tex`
- `paper/figures/feature_control_plot.tex`
- `paper/figures/failure_taxonomy_plot.tex`
- `paper/figures/fig_rwtd74_walkthrough.png`
- `paper/figures/fig_feature_controls_final.pdf`
- `paper/figures/fig_failure_taxonomy_final.pdf`
- `paper/figures/fig_rwtd_failure_cases.png`
- `paper/figures/rwtd_galplan_e1_coverage.pdf`
- `paper/figures/feature space/detexture/training_ADE_train_00005831.png`

Internal writing records:

- `rebuttal/phase1/FINAL_GAL_PLAN_MANUSCRIPT_ALIGNMENT.md`
- `rebuttal/phase1/FINAL_GAL_PLAN_WRITING_INTEGRATION_REPORT.md`

## 18. Remaining issues

Only G1 remains: two genuinely uninvolved readers must each answer 5/5 protocol questions
correctly using `GAL_PLAN_FIVE_MINUTE_READER_PACKET.md`. No scientific experiment remains
authorized or recommended.

## 19. PDF path

`paper/main.pdf`

SHA-256: `74e736a515704ef15a98da57d5f1ea7a051b4a9a0b1c6cb8670fc2c4d736824f`

## 20. Commit hash

The manuscript integration commit is recorded after this report is first committed.
