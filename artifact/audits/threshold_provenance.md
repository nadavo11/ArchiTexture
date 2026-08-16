# Threshold provenance audit

Every value below was traced to its definition site in code. Where the derivation is not recorded,
this file says so rather than reconstructing a plausible history. **No sweep was run.**

## Summary table

| Quantity | Value | Used where | Provenance | RWTD-informed? | Safe paper wording |
| --- | ---: | --- | --- | --- | --- |
| Failure-audit success threshold `T` | 0.50 | `scripts/campaign/final_campaign.py:495` `_classify(..., 0.5)`; drives the whole operational taxonomy | Hard-coded literal. No derivation recorded. A **sensitivity at T=0.7 already exists** and is shipped (`results/failure_audit/threshold_sensitivity.csv`) | **Cannot be established.** No evidence it was fitted; equally no record of it being pre-registered | "We report the taxonomy at a fixed diagnostic threshold of 0.5 and give the full distribution at 0.7 in the appendix." |
| Availability coverage thresholds | 0.5 / 0.7 / 0.9 | `final_campaign.py:346`, `results/proposal_availability/threshold_coverage.csv` | Hard-coded reporting grid, all three reported side by side | **No** — nothing is selected; all three are shown | "Coverage is reported at three fixed thresholds (0.5, 0.7, 0.9)." |
| Pair-compatibility threshold | 0.44 | Stage-A grouping, applied at inference | **Fitted automatically** on the synthetic validation split: max F1 over 26 values in [0.30, 0.80] (`ptd_learned.py:879`) | **No** — synthetic validation only | see §"Safe sentences" |
| Set-scorer selection threshold | 0.30 | Grouped-candidate scoring | **Fitted automatically**: max recall subject to precision ≥ 0.90, 59 values in [0.30, 0.88] (`ptd_v4_set.py:394`) | **No** | see below |
| Coverage-scorer selection threshold | 0.35 | Grouped-candidate scoring | **Fitted automatically**: max F1, 52 values in [0.35, 0.86] (`ptd_v6_coverage.py:545`) | **No** | see below |
| Partition-scorer selection threshold | 0.41 | Core partition commitment | **Fitted automatically**: max F1, 59 values in [0.30, 0.88] (`ptd_v8_partition.py:915`) | **No** | see below |
| Repair-classifier decision boundary | 0.50 | Safe-switch decision at inference | Library default (`cls.predict`), never tuned | **No** | "the classifier's default decision boundary" |
| Repair ranking offset (`support_prior_weight`) | 0.0 | Ranking repair candidates | Runner default; disabled, so ranking is the raw predicted gain | **No** | "candidates ranked by predicted gain" |
| Candidate-family merge threshold | 0.50 | `build_rwtd_proposal_oracles.py:30` `FIXED_MERGE` | **Restates the library default** `MergeConfig.merge_threshold` (`texturesam_v2/merge.py:41`). Not a value chosen for this analysis | **No** — it is the code default | "the library's default grouping configuration" |
| Candidate-family texture weight | 0.65 | same `FIXED_MERGE` | Library default `MergeConfig.w_texture` (`merge.py:42`) | **No** | same |
| Candidate-family boundary weight | 0.30 | same | Library default `MergeConfig.w_boundary` (`merge.py:43`) | **No** | same |
| Candidate-family heterogeneity penalty | 0.20 | same | Library default `MergeConfig.w_hetero` (`merge.py:44`) | **No** | same |
| Candidate-family adjacency dilation | 3 px | same | Library default `MergeConfig.adjacency_dilation` (`merge.py:40`) | **No** | same |
| Minimum region area | 24 px | Candidate de-duplication and proposal loading | Hard-coded argument default (`build_rwtd_proposal_oracles.py:64`). No derivation recorded | **Cannot be established** | "regions below a fixed 24-pixel floor are discarded" |
| Top-k union cap | k ≤ 6 | `_topk_unions(..., max_k=6)` (`build_rwtd_proposal_oracles.py:106`) | Hard-coded default. No derivation recorded | **Cannot be established** | "unions of up to six proposals" |

## Operational precedence rules

The failure taxonomy is a **fixed precedence chain**, not a scored assignment
(`final_campaign.py:457-478`). Order, first match wins:

1. `SUCCESS` if final ≥ T — terminal
2. `NO_SUITABLE_CANDIDATE` if the candidate-family best < T
3. `GOOD_SINGLE_NOT_SELECTED` if a single proposal ≥ T
4. `FRAGMENTS_GROUPING_FAILS` if a grouped candidate ≥ T
5. `CORRECT_GROUPING_UNDERCOVERAGE` if core ARI ≥ **0.30** and (final − core) ≥ **0.05**
6. `REPAIR_MADE_WORSE` if final < core − **0.05**
7. `WRONG_CHOICE_AVAILABLE` if (family best − final) ≥ **0.15**
8. `LOW_MARGIN_AMBIGUITY` if decision margin < **0.05**

The five secondary constants (0.30, 0.05, 0.05, 0.15, 0.05) are hard-coded literals with **no recorded
derivation**. They only affect how non-successful images are *labelled*, never any reported metric.
The categories are exhaustive and mutually exclusive by construction.

## What is and is not established

**Established — the learned thresholds have clean provenance.** All four (0.44, 0.30, 0.35, 0.41) are
selected by a deterministic sweep over a fixed grid, optimising a fixed criterion, on a **synthetic
validation split**. The selection code is in the released bundles' training modules. None involves
RWTD. This is a genuinely defensible statement and stronger than "fixed implementation default".

**Not established — the diagnostic and family constants.** T = 0.50, the 24-pixel floor, the k ≤ 6 cap,
and the five taxonomy constants are hard-coded with no recorded rationale. They first appear in the
earliest published commit in this repository (`7a209d12`, 2026-04-17), and no earlier history exists
here, so *when and why* they were chosen is unrecoverable.

**Mitigating facts worth stating.** The candidate-family constants are not bespoke choices at all —
they are verbatim the `MergeConfig` class defaults. And a T = 0.7 sensitivity for the failure taxonomy
already exists and ships with the artifact, so the 0.50 choice is not load-bearing in the way a
reviewer might fear.

Two thresholds (0.30 for the set scorer, 0.35 for the coverage scorer) landed exactly on the **lower
edge of their sweep grids**, meaning the criterion saturated. Worth knowing; not worth a paper
sentence.

## Does any current paper sentence overstate independence?

**No sentence in the current manuscript overstates threshold independence** — because no sentence
discusses threshold provenance at all. I checked every occurrence of "threshold" in
`paper/sections/*.tex`, `abstract.tex`, and `appendix.tex`.

The risk is therefore one of *omission*, not overstatement. The reviewer asked the question; the paper
currently gives no answer. Adding the safe sentences below closes it.

## Safe sentences

For the learned thresholds:

> All learned decision thresholds are selected by a deterministic sweep on a synthetic validation
> split — maximum F1, or maximum recall at precision ≥ 0.90 for the set scorer — and are stored in the
> released model bundles. The repair step uses the classifier's default decision boundary. No
> threshold is tuned on the evaluation benchmark.

For the diagnostic threshold:

> The operational failure taxonomy uses a fixed diagnostic threshold of 0.5; we report the full
> category distribution at 0.7 in the appendix, where the ordering of categories is unchanged.

For the candidate family:

> Grouped candidates are built with the implementation's default configuration (merge threshold 0.50;
> texture, boundary, and heterogeneity weights 0.65 / 0.30 / 0.20; 3-pixel adjacency dilation), with a
> fixed 24-pixel minimum region area and unions of up to six proposals.

**Do not write** that the diagnostic threshold, the area floor, or the top-k cap were validated,
pre-registered, or chosen on development data. There is no evidence for any of those claims.
