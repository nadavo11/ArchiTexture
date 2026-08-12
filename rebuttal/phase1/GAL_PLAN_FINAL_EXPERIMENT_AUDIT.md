# Gal plan final experiment audit

Date: 2026-08-12

Audit base: `8e64f07c58c794281870f950cb0436f4792b032d` in isolated worktree `ArchiTexture-gal-plan-closure`

Experiment freeze: active; no manuscript, deployed model, proposal, prediction, or training-data changes

## Source audit

Gal's plan was read from `/home/nada/Downloads/WACV_2027_Texture_Evidence_Revision_Plan.docx` (the only local file matching the requested title; the on-disk name has no ` (1)` suffix). The binary intake, exact-inference, training-reproducibility, evaluator-parity, writer-update, asset registry, model registry, retained oracle/baseline results, and final manuscript were cross-checked.

`EXPERIMENT_REGISTRY.yaml` is not present in this repository or elsewhere under the searched `/home/nada` tree. It therefore cannot serve as evidence. This is an explicit missing audit input, not silently replaced. The extant `results/EXPERIMENT_LEDGER.md`, result files, registries, and checksum-verified handoff are used below.

## E1–E10 disposition

| Item | Exact status | Evidence and rationale |
| --- | --- | --- |
| E1 proposal-bank decomposition | **COMPLETE** | Newly computed on fixed matched-253 with the exact 9,740-mask bank after 9,740/9,740 file-hash validation and aggregate digest `bbee5007889dd274855a63be33c52a561cbae9152e4e766750458acd0530224c`. See `artifact/results/rwtd_galplan_e1_summary.json`, `rwtd_galplan_e1_oracles.csv`, `rwtd_galplan_e1_coverage.csv`, and `artifact/figures/rwtd_galplan_e1_coverage.pdf`. |
| E2 no/simple learning baselines | **BLOCKED BY UNRECOVERABLE HISTORICAL TRAINING DATA** | All five no-learning arms are now complete on the exact bank and matched evaluator. The requested logistic and MLP selectors cannot be trained comparably because exact descriptor/target rows, source example identities, and train/validation membership are absent. The recovered rescue logistic model is a different 107-D safe-switch component and is not relabeled as Gal's linear selector. |
| E3 supervision scaling | **BLOCKED BY UNRECOVERABLE HISTORICAL TRAINING DATA** | The historical 100% generated-supervision population cannot be identified. Exact Stage-A/acute scene/pair manifests, rows/targets, split membership, deterministic ordering, and deployed seed were never found. See `GAL_TRAINING_REPRODUCIBILITY_REPORT.md` and `GAL_BINARY_FINAL_INTAKE_REPORT.md`. No replacement population was created. |
| E4 cross-representation controls | **COMPLETE** | Matched fixed-253 controls include SAM2.1-small, SAM2.1-large, DINOv3, and segmentation-oriented Mask2Former under identical grid, clustering, population, and Family-A evaluator. Paired intervals are in `results/statistics/feature_bootstrap_summary.csv`; protocol is in `paper/tables/feature_parity.tex`. |
| E5 uncertainty and seed variance | **BLOCKED BY UNRECOVERABLE HISTORICAL TRAINING DATA** | Paired bootstrap uncertainty for frozen outputs is complete (`results/statistics/{feature,proposal}_bootstrap_summary.csv`). Learned-readout training seed variance is not inference determinism and cannot be run without the historical population described under E3. |
| E6 failure audit | **COMPLETE** | Exact full-256 deployed population, measurable precedence rules, exhaustive categories, and threshold sensitivity are retained in `results/failure_audit/`. Exact deployed predictions were independently reproduced 256/256 byte-identically (`GAL_EXACT_INFERENCE_REPRODUCTION_REPORT.md`). |
| E7 descriptor ablation | **COMPLETE WITH EQUIVALENT STRONGER CONTROL** | The descriptor-sensitive Stage-A comparison holds the bank/readout family fixed across handcrafted, frozen PTD, and hybrid descriptors (`artifact/results/rwtd_galplan_e7_descriptor_ablation.csv`). The main matched fixed-253 feature experiment supplies the missing seeded-random information control under an even stricter identical deterministic head (`results/statistics/feature_bootstrap_summary.csv`). This combination addresses descriptor information and random-grid recovery without retraining an unrecoverable historical head. |
| E8 proposal-source robustness | **COMPLETE** | Frozen consolidation weights were held fixed while the released dense source was swapped for SAM2.1-large, with no retraining. See `artifact/results/rwtd_galplan_e8_proposal_source_swap.csv` and `paper/tables/proposal_swap.tex`. |
| E9 boundary-difficulty stratification | **OPTIONAL / NOT NEEDED** | The exact operational taxonomy, threshold sensitivity, oracle gap, and ambiguity/commitment analysis already expose the reviewer-facing failure structure. A new multi-axis difficulty campaign is not required after Tier-1 closure and would not change a main claim. |
| E10 multi-region/oracle-K | **OPTIONAL / NOT NEEDED** | Quantitative DeTexture/ADE20K analysis was intentionally removed from manuscript scope because its population manifest was unrecoverable. No headline or main claim depends on oracle-K; `paper/sections/03_problem_formulation.tex` explicitly places ADE20K outside scope. |

## E1 exact decomposition

Population: RWTD fixed matched-253 IDs from `outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv`. Evaluator: Family-A per-image partition-invariant mIoU/ARI. Ground truth is read only for oracle selection/scoring after all candidate construction and ranking are fixed.

The recovered filenames preserve a unique contiguous `m000…mNNN` ordering. Across 256/256 images, mask areas are non-increasing in that order, matching the retained bank builder's fixed area-rank semantics. The requested top-k curve is therefore **best single proposal among the first k ranked proposals**. It is not an arbitrary union, an arbitrary subset, or the older `fixed_topk_union` result.

| Quantity | k | Mean mIoU | Mean ARI | mIoU ≥0.5 | ≥0.7 | ≥0.9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank-top-k best proposal | 1 | 0.7559 | 0.4988 | 84.58% | 63.64% | 35.18% |
| Rank-top-k best proposal | 3 | 0.8399 | 0.6776 | 92.89% | 81.42% | 53.75% |
| Rank-top-k best proposal | 5 | 0.8716 | 0.7417 | 95.26% | 87.35% | 62.06% |
| Rank-top-k best proposal | 10 | 0.8796 | 0.7642 | 95.65% | 88.54% | 64.43% |
| Best single anywhere in bank | — | 0.8899 | 0.8101 | 96.05% | 90.91% | 70.36% |
| Best fixed connected-component/merge candidate | — | 0.6871 | 0.2563 | 89.72% | 42.29% | 20.95% |
| Prescribed finite-family upper | — | 0.9197 | 0.8416 | 99.21% | 96.84% | 78.26% |

The finite-family upper is the GT-selected maximum over all single proposals, candidates from the already-fixed merge configuration, and area-rank prefix unions at `k={1,3,5,10}`. It is deliberately labeled a prescribed finite-family ceiling, not an exhaustive arbitrary-subset or pixelwise bank oracle. The requested coverage curve is the 0.00–1.00 threshold sweep in `rwtd_galplan_e1_coverage.csv` and PDF.

## E2 requested-baseline map

All completed rows use bank digest `bbee5007…224c`, fixed matched-253, and Family-A per-image evaluation. Hyperparameters and selection rules were fixed in `scripts/close_gal_plan_e1_e2.py` before evaluation; no RWTD-label tuning occurred.

| requested_baseline | existing_equivalent | exact_same_or_not | proposal_bank | population | evaluator | training_data | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| largest-mask / coverage | `largest_mask_coverage` | exact requested heuristic; largest area rank | exact deployed 9,740 | matched-253 | Family A | none | COMPLETE, 0.7559 / 0.4988 |
| medoid proposal | `medoid_proposal` | exact descriptor-cosine medoid definition retained by existing baseline code | exact deployed 9,740 | matched-253 | Family A | none | COMPLETE, 0.7406 / 0.5237 |
| texture-homogeneity | `texture_homogeneity` | exact requested class; predeclared area-weighted within-region variance on fixed Lab/Sobel/Laplacian/Gabor map | exact deployed 9,740 | matched-253 | Family A | none | COMPLETE, 0.8045 / 0.7003 |
| spectral grouping | `spectral_grouping` | exact algorithm; two clusters, precomputed cosine affinity, seed 0 | exact deployed 9,740 | matched-253 | Family A | none | COMPLETE, 0.7794 / 0.5927 |
| agglomerative grouping | `agglomerative_grouping` | exact algorithm; average-linkage two-cluster descriptor grouping | exact deployed 9,740 | matched-253 | Family A | none | COMPLETE, 0.7804 / 0.5867 |
| linear logistic selector | recovered rescue logistic is **not equivalent** | not same role, descriptors, targets, or training population | exact bank available | matched-253 evaluation available | Family A available | exact historical rows/splits absent | BLOCKED BY UNRECOVERABLE HISTORICAL TRAINING POPULATION |
| small MLP selector | none | no exact equivalent | exact bank available | matched-253 evaluation available | Family A available | exact historical rows/splits absent | BLOCKED BY UNRECOVERABLE HISTORICAL TRAINING POPULATION |

Per-image and summary outputs are `artifact/results/rwtd_galplan_e2_no_learning_{per_image,summary}.csv`.

## E3/E5 hard feasibility gate

| Required item | Recovered? | Evidence |
| --- | --- | --- |
| Complete historical examples or exact feature/label matrices | No | Intake inventory contains estimator bundles and recipes, not X/y rows. |
| Deterministic identity/order of the historical 100% population | No | Stage-A 480 and acute 256 scene/pair manifests never found. |
| Train/validation membership | No | No materialized split manifest. |
| Supervision targets | No | No retained target rows tied to source IDs. |
| Preprocessing/model recipe | Partial/yes | Source and serialized estimator metadata survive, but cannot define the missing population. |
| Deployed training seed | No | Explicitly listed as never found. |

Therefore: **E3 NOT EXECUTABLE FAITHFULLY: exact historical generated-supervision population is not recoverable.** The same gate blocks learned-selector seed variance in E5 and the learned subsection of E2. No fresh synthetic population, B_mid campaign, reconstructed weak learner, or RWTD supervision was used.

## E4 and E6 verification

E4's matched fixed-253 means are SAM2.1-small 0.8901/0.8100, SAM2.1-large 0.8353/0.7255, DINOv3 0.8660/0.7632, and Mask2Former 0.8223/0.7109. Every paired difference from SAM2.1-small has a 95% mIoU and ARI interval excluding zero. The final table states the shared 64×64 grid, deterministic cosine K=2 clustering, fixed membership, and Family-A evaluator.

E6's exact full-256 categories are: success 204 (79.69%), good single not selected 44 (17.19%), fragments/grouping failure 5 (1.95%), no suitable finite-family candidate 2 (0.78%), and repair made worse 1 (0.39%). The rows sum to 256. The input final masks are the same masks reproduced byte-identically in the exact-inference audit; no rerun was needed.

## No manuscript action in this pass

The manuscript was inspected read-only. No `.tex`, bibliography, figure, or checklist file was changed. Scientific numbers and claims remain frozen.
