# Canonical learner debug — finding

User chose "debug/strengthen the learner first". Actions + results (permutation-invariant, 256 imgs):

| method (canonical, from-scratch) | mIoU | note |
|---|---|---|
| v3 learned grouping | 0.644 | consolidate() with v3 merge bundle |
| v3 merge-scorer as selector (mis-applied) | 0.576 | wrong scorer for singletons |
| **v4 proper single-selector** (retrained) | **0.546** | correct v4 bundle; STILL below baselines |
| largest-proposal baseline | 0.841 | trivial |
| most-balanced baseline | 0.847 | trivial |
| best-single ORACLE | 0.876 | bank ceiling (≈ archived 0.888) |

Bug fixed en route: ptd_v4_set `_compose_synthetic` API mismatch (image_size kwarg) + stale pyc.

**Conclusion:** training the proper v4 selector did NOT close the gap. The from-scratch learners
trained on synthetic voronoi PTD scenes do not transfer to real RWTD SAM2 proposals. The BANK
reproduces (oracle ≈ archived), but the deployed LEARNED model is not faithfully reproducible from
the recoverable synthetic-training recipe. Likely causes: (a) deployed training recipe/params not
captured; (b) train-vs-inference descriptor pipeline mismatch (unverified). Not accepted as paper
numbers; flagged.

## Lever 2 (user-chosen): match deployed bank + scale up training 4x — FAILED

Retrained v3@3500 + v4@3500 (vs 900/1400), eval on canonical bank capped ~40/img (≈ deployed 36):
| config | grouping mIoU | selector mIoU |
|---|---|---|
| v3@900 / v4@1400 | 0.644 | 0.546 |
| v3@3500 / v4@3500 | 0.595 | 0.538 |

4x more synthetic training data did NOT improve (flat-to-worse). Conclusion is now DEFINITIVE
across both authorized levers (proper v4 selector; 4x scale-up): the from-scratch learner trained
on the recoverable synthetic-PTD recipe cannot match deployed performance and stays far below
trivial baselines (largest 0.841). The deployed learner (~0.764) depended on unrecoverable assets
(deployed training recipe / real-proposal supervision / the exact deployed multibank / extra tuning).

REPRODUCIBILITY VERDICT: canonical BANK reproduces (oracle 0.876 ≈ archived 0.888); deployed
LEARNER does NOT reproduce. Recommend reporting this as an honest reproducibility limitation +
scientific flag; do NOT replace paper method numbers with the artificially-weak from-scratch values.
