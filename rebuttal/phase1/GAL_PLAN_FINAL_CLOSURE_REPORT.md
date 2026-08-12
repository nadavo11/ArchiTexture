# Gal plan final closure report

Date: 2026-08-12
Decision scope: experiments and submission gates only; manuscript unchanged

## Final matrix

| Item | Gal requirement | Existing evidence | New work | Final status | Paper consequence |
| --- | --- | --- | --- | --- | --- |
| E1 | Single, rank-top-k `{1,3,5,10}`, merge, finite bank ceiling, threshold fractions, coverage curve on matched RWTD | Exact 9,740-mask bank and earlier single/merge/finite-family diagnostics; earlier `fixed_topk_union` was not the requested curve | Validated all bank hashes and preserved area rank; computed all requested matched-253 quantities and coverage PDF | **COMPLETE** | Proposal-evidence decomposition is acceptance-ready; no manuscript edit in this pass |
| E2 | Largest, medoid, homogeneity, spectral, agglomerative, logistic, MLP on same bank/population/evaluator/training data | Medoid/spectral/agglomerative retained but prior audit predated exact bank recovery; recovered learned singleton/full deployment use different learner roles | Recomputed five exact no-learning controls on checksum-verified bank. Applied hard gate to logistic/MLP | **BLOCKED BY UNRECOVERABLE HISTORICAL TRAINING DATA** for requested learned arms; no-learning portion complete | Exact no-learning + oracle + recovered learned singleton/full stack isolates the reviewer-facing confound; disclose logistic/MLP deviation, do not fabricate |
| E3 | Nested 0/1/5/10/25/50/100% historical supervision, ≥3 seeds | Recipes/bundles survive; source population does not | Re-audited complete handoff and registries; no run authorized by gate | **BLOCKED BY UNRECOVERABLE HISTORICAL TRAINING DATA** | Retain historical-training limitation; no substitute curve |
| E4 | Matched SAM2.1-small/large, DINOv3, segmentation representation, intervals | Fixed-253 table and paired bootstrap files | Verified preprocessing, evaluator, membership, and intervals; no rerun | **COMPLETE** | Specificity and cross-representation claims supported |
| E5 | Paired uncertainty plus learned-readout seed variance | Paired feature/proposal intervals complete | Verified paired files; applied E3 gate to training seeds | **BLOCKED BY UNRECOVERABLE HISTORICAL TRAINING DATA** for seed variance; frozen-output uncertainty complete | Do not describe inference determinism as training variance |
| E6 | Exact measurable operational taxonomy | Full-256 rule-based audit and exact predictions | Reconciled counts with 256/256 byte-identical inference evidence; no rerun | **COMPLETE** | Current failure claims stand |
| E7 | Descriptor ablation, parameter-matched/random control | Fixed Stage-A handcrafted/PTD/hybrid ablation; matched primary random-feature control | Repackaged exact retained rows for durable audit | **COMPLETE WITH EQUIVALENT STRONGER CONTROL** | Combined evidence addresses information and random-grid confounds without historical-head retraining |
| E8 | Frozen proposal-source swap | Released bank versus SAM2.1-large source swap, no retraining | Repackaged exact retained rows | **COMPLETE** | Existing appendix stress-test wording is sufficient |
| E9 | Boundary/texture/fragmentation/margin stratification | Exact taxonomy, threshold sensitivity, oracle gap, and ambiguity/commitment diagnostics | Audit only | **OPTIONAL / NOT NEEDED** | No reviewer-facing Tier-1 hole remains; no new campaign recommended |
| E10 | Multi-region K estimation/sensitivity | ADE20K quantitative population unreconciled and removed from scope | Verified no main claim relies on DeTexture/ADE20K or oracle-K | **OPTIONAL / NOT NEEDED** | Scope discipline is preferable to an incomparable replacement |
| G1 | Two uninvolved readers answer after five minutes | No valid human sign-offs exist | Created `GAL_PLAN_FIVE_MINUTE_READER_PACKET.md` with five questions and blank two-reader sign-off | **PENDING HUMAN VALIDATION — NOT PASS** | Two genuinely uninvolved 5/5 responses are still required; code cannot self-certify this gate |
| G2 | Separate bank availability, no-learning, feasible simple learning, full readout | Exact oracle, learned singleton, full deployment | Added five matched no-learning controls; documented learned-baseline impossibility | **PASS WITH DOCUMENTED DEVIATION** | The separation is scientifically sufficient: bank ceiling → broad no-learning suite → recovered learned singleton/full deployment. Exact logistic/MLP training comparison remains unavailable |
| G3 | Cross-representation specificity | SAM2.1-small/large, DINOv3, Mask2Former, other controls | Verified matched protocol and significant paired differences | **PASS** | Claim remains accessibility across strong frozen representations, not SAM uniqueness |
| G4 | Matched headline statistics and intervals | Feature and proposal bootstrap summaries | Verified populations/units; refused unavailable training-seed variance | **PASS** | Statistical support is correctly scoped |
| G5 | One clean command or released predictions | Existing entry point referenced a missing forensic oracle file and could fail clean checkout | Made entry point self-contained over released frozen results; clean detached checkout + new Python 3.13.9 venv (NumPy 2.5.2, PyYAML 6.0.3) passed 21/21 | **PASS** | `python reproduce_main.py --config configs/wacv_main.yaml` works from the tested clean snapshot `e9e5f129320a7b56e2464e1eef30beacce2c61c2` |
| G6 | Natural-image value and decomposition | RWTD primary task, exact full-256 taxonomy, matched-253 E1/E2 | Added complete matched proposal/no-learning decomposition | **PASS** | Natural-image evidence is direct and measurable |
| G7 | No main dependence on ControlNet or oracle-K | ControlNet labeled supplementary; ADE20K quantitative out of scope; oracle analyses diagnostic | Read-only manuscript verification | **PASS** | Main claim remains disciplined |

## New experiments successfully completed

- E1 rank-top-k best-proposal curve at `k={1,3,5,10}` on the exact checksum-verified deployed bank and fixed matched-253 population.
- E1 matched-253 best-single, fixed connected-component/merge, prescribed finite-family upper, threshold fractions, and 101-point coverage curve.
- E2 matched-253 largest-mask/coverage, medoid, texture-homogeneity, spectral grouping, and agglomerative grouping controls with no RWTD-label tuning.
- G5 clean-checkout reproduction test: 21/21 checks passed with the documented command in a newly created dependency-minimal virtual environment.

Key new values are recorded in `artifact/results/rwtd_galplan_e1_summary.json` and `rwtd_galplan_e2_no_learning_summary.csv`. The strongest new automatic no-learning row is texture homogeneity at 0.8045 mIoU / 0.7003 ARI. The rank-top-k mIoU curve is 0.7559, 0.8399, 0.8716, and 0.8796 for k=1,3,5,10.

## Planned experiments impossible to conduct faithfully

- E2 logistic and small-MLP selectors on the same historical descriptor/target population.
- E3 historical supervision scaling at 0/1/5/10/25/50/100% with nested subsets and three seeds.
- E5 learned-readout training seed variance.

All three require source example identities, exact feature/target rows, deterministic historical population membership, and train/validation membership that are absent from the recovered handoff. Creating a new generated population would violate comparability and the explicit data gate.

## Planned experiments superseded by stronger evidence

- E7's reviewer-facing descriptor question is covered by the fixed Stage-A handcrafted/PTD/hybrid ablation together with the main matched fixed-head random-feature and cross-representation controls.
- E8 is already satisfied by the frozen SAM2.1-large proposal-source swap with unchanged consolidation weights.
- E9's visible failure question is covered by the exact operational taxonomy, oracle gap, threshold sensitivity, and ambiguity diagnostics; a new Tier-2 campaign is not warranted.
- E10 is superseded by removing unreconciled quantitative DeTexture/ADE20K analysis and keeping all oracle tests explicitly diagnostic.

## Remaining work before writing

- Obtain two genuinely uninvolved five-minute reader responses using `rebuttal/phase1/GAL_PLAN_FIVE_MINUTE_READER_PACKET.md`; require 5/5 correct from both before marking G1 PASS.
- Review the newly generated audit/results during final paper review. No additional experiment, dataset, architecture, retraining, or manuscript change is authorized by this closure pass.

The only open submission gate is human protocol-comprehension validation. Artifact reproduction itself passed cleanly.

## Manuscript and repository discipline

- Manuscript changes: **none**.
- Checklist changes: **none**.
- Deployed binaries/predictions: **unchanged**.
- Push status: **NOT PUSHED**.

## Recommendation

`RETURN TO WRITING`
