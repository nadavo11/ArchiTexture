# RWTD data-use and development-protocol audit

Prompted by the reviewer remark that "strongest conclusions rest on one small natural-image benchmark,
apparently without an independent development protocol."

## Final verdict

> **Some choices are independent, but a complete independent development protocol is not auditable.**

RWTD ground truth never enters any *training* objective and never enters *inference*. But at least one
load-bearing method choice — the frozen pyramid level — was made by comparing options on RWTD, and no
archived RWTD development split governs that choice. The paper must not claim an independent
development protocol.

## Summary table

| Component | RWTD train | RWTD validation / tuning | RWTD method selection | RWTD final scoring | Independently auditable? |
| --- | --- | --- | --- | --- | --- |
| Frozen feature diagnostic — clustering readout | **No** | **No** | **No** (K=2, cosine, farthest-point init, 25 iters, tol 1e-4 are all fixed by the task definition or are library defaults) | **Yes** (permutation choice + mIoU/ARI only) | **Yes** |
| Frozen feature diagnostic — **choice of feature tensor (`fpn_2`)** | No | No | **YES** | Yes | **No** — see below |
| Frozen feature diagnostic — pooling / grid | **No** | **No** | **No** (SAM2.1-small is natively 64x64; the resample is bit-exactly the identity) | Yes | **Yes** |
| Fixed proposal controls (medoid, spectral, agglomerative, greedy, affinity-CC) | **No** | **No** | **No** (rules are parameter-free or use library defaults) | **Yes** | **Yes** |
| Proposal availability / oracle rows | **No** | **No** | **No** | **Yes — by construction the candidate is chosen with GT** | **Yes**, as an explicitly labelled ceiling |
| Learned proposal pipeline — encoder | **No** (30K/6K PTD texture images) | **No** | No | Yes | **Yes** |
| Learned proposal pipeline — Stage-A / v3 / v4 / v6 / v8 learners | **No** (480 / 900 / 270 / 1800 / 160 PTD synthetic scenes) | **No** (all val splits are synthetic) | No | Yes | **Yes** |
| Learned proposal pipeline — repair / safe-switch + gain regressor | **No** (256 PTD synthetic scenes) | **No** (564 synthetic val pairs, 51 val groups) | No | Yes | **Yes** |
| Learned proposal pipeline — repair thresholds | No | No | **Not establishable** — `repair_core_prob` 0.85, `oracle_slack` 0.01, `safe_min_ari_gain` 0.0 are recorded in the bundle metrics but their derivation is not retained | Yes | **No** |
| Learned proposal pipeline — route design (merge -> core -> rescue ordering) | No | No | **Not establishable** — the design history is not archived | Yes | **No** |

## Evidence per row

### Frozen feature diagnostic

- `scripts/feature_clustering/run_fixed253_feature_controls.py` carries the literal field
  `"label_access": "evaluation_only"` in every emitted record, and the only place a label enters is
  `evaluate_probe_partition(sample=s, coarsest_grid_label_map=lab)` at scoring time.
- The clustering is deterministic with **no seed and no restarts**, so there is no seed to tune.
- **Exception — the feature level.** `artifact/audits/fpn2_provenance_audit.md` establishes that the
  earliest retained evidence of the `fpn_2` choice is a **2026-03-25 RWTD-evaluated level comparison**
  (`research-site/site/experiments/sam3-stage2-coarse-vs-fine-probe/`, `dataset_id: aviadcohz/RWTD`,
  227 test images, a probe trained on an RWTD `train` split). That is method selection on RWTD.
  Its split membership is **not retained here**, so overlap with fixed-253 cannot be excluded.

### Fixed proposal controls

- Built in `results/proposal_baselines/`. The formulas are fixed rules over the frozen bank with no
  fitted parameters, so there is nothing for RWTD to tune.
- **The texture-homogeneity rule (F3) was never run** (`BLOCKED`), so no claim about it is auditable.
- The distinction the paper needs: these are *final evaluation* rows; the oracle rows are
  *GT-aided selection* rows; neither is *method development*.

### Learned proposal pipeline

- Every retained training-count artifact records **synthetic scene counts** (`num_samples_generated`,
  `synthetic_samples_generated`) and every validation figure is on synthetic data
  (`val_groups`, `val_pairs`, `val_auc`). No RWTD image or label appears on the training side.
- The deployed inference command loads pre-trained bundles by path and never opens RWTD labels; the
  intended claim "PTD-generated supervision, no RWTD GT at prediction" **is verified by the archive**.
- What the archive does *not* prove: that the thresholds (0.44, 0.30, 0.35, 0.41, 0.85) and the route
  ordering were chosen without looking at RWTD scores. Their derivation is simply not recorded. This
  is an absence of evidence, not evidence of contamination, and should be stated that way.

### The contemporaneous no-leakage lock manifest

`external/gal_binary_handoff_working/gal_deployed_binary_handoff/configs/no_leakage_lock_manifest.json`,
generated **2026-03-05T10:34:51Z**, declares:

```json
"protocol": {
  "external_training_data": "PTD only",
  "rwtd_label_training": false,
  "rwtd_label_hparam_search": false,
  "rwtd_labels_used_only_for_final_eval_reporting": true
}
```

and pins SHA-256 hashes for six training/eval scripts and the downstream evaluation artifacts.

**How much weight this carries.** It is a *contemporaneous self-declaration with hash pinning*, which
is meaningfully better than a retrospective assertion: the hashes let a reader confirm that the scripts
in the handoff are the ones the declaration was made about. It is **not** an independent audit, and it
has two scope limits the writer must respect:

1. It covers the **proposal route only**. It says nothing about the frozen-feature diagnostic.
2. It is dated **2026-03-05**, twenty days *before* the RWTD level-selection study of 2026-03-25.
   It therefore cannot and does not vouch for the `fpn_2` choice.

So it supports the narrow claim "no RWTD labels in proposal-route training or hyperparameter search",
and does not support a general independent-development-protocol claim.

## Sentence the paper can safely use

> RWTD is used for evaluation only: no RWTD image or label enters any training objective, and no RWTD
> ground truth is available at inference. Supervision for every learned component comes from
> procedurally generated texture scenes, and all validation splits are synthetic. We do not, however,
> claim an independently archived development protocol on RWTD: the frozen pyramid level was fixed
> after exploratory comparisons on RWTD, and the derivation of several fixed thresholds is not
> recoverable from the retained artifacts. Readers should treat RWTD as a benchmark on which some
> method choices were made, not as a held-out test set.

## Sentences the paper must not use

- ~~"RWTD was held out and never used for development."~~
- ~~"All design decisions were made on synthetic data alone."~~
- ~~"We used an independent RWTD development split."~~
- ~~"No RWTD-informed choices were made"~~ — the feature level was one.
