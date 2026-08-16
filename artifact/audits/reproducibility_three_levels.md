# Three-level reproducibility audit

Executed in this audit on the current repository state (branch `gal-artifact-verification`,
HEAD `10be60aa`). Every status below is the outcome of a command I ran, not a retained claim.

| Level | Verdict |
| --- | --- |
| Analysis reproduction | **EXACT** |
| Deployed inference reproduction | **EXACT** (after a config fix — see below) |
| Historical retraining reproduction | **PARTIAL** |

---

## Level 1 — Analysis reproduction: **EXACT**

```bash
python reproduce_main.py --config configs/wacv_main.yaml
```

Exit 0. `OVERALL: PASS (18/18 checks)`. Report written to `artifact/REPRODUCTION_REPORT.md`.

Regenerated from frozen per-image artifacts, with no retraining and no model loading:

| Output | Status |
| --- | --- |
| Table 1 — feature clustering, fixed-253, 8 sources | VERIFIED (all 8 rows) |
| Table 2 — proposal availability | VERIFIED |
| Table 3 — automatic methods | VERIFIED |
| Paired bootstrap intervals | VERIFIED |
| Failure-audit summaries | VERIFIED |
| FPN level + fusion ablation | VERIFIED separately by `run_fpn_level_ablation.py --verify-existing`: 0 failures / 28 checks, all 2,783 stored prediction hashes match |

**Correction to a prior claim.** The audit request refers to a previous "21/21 PASS". This repository
does not produce 21 checks. Both the committed and the freshly regenerated
`artifact/REPRODUCTION_REPORT.md` report **18/18**, with 1 recorded BLOCKED entry
(`blocked/supervision_scaling`). Do not write "21/21" in the paper.

Recorded as blocked, not synthesized: supervision scaling; `proposal_baselines` F1/F2/F3/F5/F6;
the top-k sweep for k in {1,3,5,10}.

## Level 2 — Deployed inference reproduction: **EXACT**

```bash
python reproduce_deployed_rwtd.py --config configs/deployed_rwtd.yaml --repath --compare
```

### A packaging defect I had to fix first

As shipped, **this command could not run at all**. `configs/deployed_rwtd.yaml` embeds
`${handoff_root}` inside YAML *flow* mappings, where an unquoted `${` opens a nested flow mapping, and
two keys (`rescue_bundle:`, `rescue_metrics:`) had no space after the colon so they were not parsed as
keys. `yaml.safe_load` raised `ParserError` before any work began. The committed version at HEAD has
the same defect, so the entry point the paper's Reproducibility Note and Appendix promise has never
been runnable from a clean checkout.

Fixed in this audit by quoting the ten `path:` values and adding two spaces. **No hash, path, or
expected value was changed.**

### A second defect: `--repath` is destructive and unguarded

`repath()` rewrites the v4/v6/v8/rescue pickles **in place** to repoint an embedded absolute path. That
changes their SHA-256, so after one `--repath` run `validate()` fails permanently on those four assets
and the script exits 2 before doing anything. A first-time user gets exactly one successful run.

Confirmed and worked around: the pristine bundles inside `GAL_DEPLOYED_BINARY_HANDOFF.zip` hash to
exactly the four values the config expects (`ae7b6cf5...`, `5eae5a3b...`, `ae8bfebf...`, `24855a18...`),
which proves the config hashes are correct and the working copies had simply been mutated by an earlier
run. I restored them from the zip and re-ran.

**Recommendation:** `--repath` should write to a copy, or `validate()` should record a post-repath hash.

### Result after restoring pristine assets

Asset gate — **8/8 MATCH**:

| Asset | SHA-256 (16) | Status |
| --- | --- | --- |
| encoder `ptd_encoder_swinb_pre_ring.pt` | `b0247179a34c57c5` | MATCH |
| v3 graph bundle | `39a0421feaebf6d4` | MATCH |
| v4 set bundle | `ae7b6cf59632d8c9` | MATCH |
| v6 coverage bundle | `5eae5a3b34c22fce` | MATCH |
| v8 partition bundle | `ae8bfebf47d3a7e7` | MATCH |
| rescue bundle (safe-switch + gain) | `24855a18aac55271` | MATCH |
| proposal bank `payload` | `bbee5007889dd274` | MATCH (content digest) |
| v9 core masks / expected predictions | — | PRESENT |

Pipeline execution and byte comparison:

```
COMPARE vs archived predictions: byte_identical=256 differing=0
EXIT=0
```

> **256 / 256 byte-identical PASS**

Recomputed metrics from the fresh run:

| Metric | Recomputed | Config `expected` | Paper |
| --- | --- | --- | --- |
| `acute_miou` (final) | 0.7641839986254058 | 0.7641839986254058 | 0.7642 |
| `v9_miou` (core, no repair) | 0.7457527132045461 | — | 0.7458 |
| `delta_miou_vs_v9` (repair gain) | 0.018431285420859787 | — | +0.0184 |

All three agree exactly. Because the masks are byte-identical to the archived predictions, every
Family-A and Family-B score derived from them is unchanged by construction.

Components exercised: 256 RWTD images; the 9,740-mask frozen bank (mean 38.05, min 29, max 51 per
image); the frozen Swin-B texture encoder; the v9 core masks; the v3/v4/v6/v8 learned bundles; the
balanced-logistic safe-switch classifier and its HistGBT gain regressor.

Environment: `external/gal_env/openworldsam_reproducer` (torch 2.5.1+cu121, scikit-learn 1.7.2,
timm 0.6.13) with `PYTHONNOUSERSITE=1`.

## Level 3 — Historical retraining reproduction: **PARTIAL**

| Asset | Status | Evidence |
| --- | --- | --- |
| Training *code* (`run_strict_ptd_*`, rescue trainer) | **retained** | In the handoff `code/` tree; six scripts SHA-256-pinned in `configs/no_leakage_lock_manifest.json` |
| Generated training-scene **counts** | **retained** | 480 / 900 / 270 / 1800 / 160 / 256 in the sibling `*_metrics.json` files |
| Generated training-scene **manifests** (which scenes) | **missing** | No scene list, image list, or scene-parameter dump anywhere in the handoff |
| Source **pair** manifests (which texture pair per scene) | **missing** | Same |
| **Split membership** (train vs val assignment) | **missing** | Only aggregate counts (`val_groups`, `val_pairs`) survive |
| **Sample ordering** | **missing** | Not recorded |
| **Global seed** | **missing** | No `seed` key in any bundle or metrics file. `seed1337` appears only in secondary prose (`rebuttal/ALGORITHM_*.md`), never in a training artifact |
| **Per-library seeds** (numpy / torch / sklearn) | **missing** | Not recorded |
| Exact training **configs** (thresholds, taus) | **retained** | `pair_threshold` 0.44, selector thresholds 0.30 / 0.35 / 0.41, `coverage_tau_area/cov`, `separation_tau`, `repair_core_prob` 0.85, `oracle_slack` 0.01 all present |
| **Dependency versions** | **retained** | `environment/environment_deployed.yml`, `requirements_deployed_lock.txt`, `openworldsam_env_package_versions.tsv`, conda history head/tail |
| **Model initialization** | **retained for the encoder** (`timm` ImageNet-pretrained `swin_base_patch4_window7_224`), **n/a** for the tree/linear learners | encoder checkpoint metadata |
| **Learner versions** | **retained** | `feature_version` string in every bundle: `ptd_learned_v3_graph`, `..._v4_set`, `..._v6_coverage`, `..._v8_partition`, `ptd_acute_rescue_v1` |
| Trained **weights** themselves | **retained, hash-pinned** | All six bundles + encoder |

**What can be reproduced:** the training *procedure* — same code, same hyperparameters, same
dependency versions, same generator, same scene counts — can be re-executed today, yielding models of
the same class trained the same way.

**What cannot be made historically identical:** the *specific* trained bundles. Without the scene
manifests, split membership, sample ordering, and seeds, a rerun draws a different sample of synthetic
scenes and a different train/val partition, so the resulting weights will differ and the reported
inference numbers will not be reproduced bit-for-bit. This is a retention gap, not a methodological
one.

## Paper-ready wording

> The released artifact supports two levels of reproduction exactly. A single analysis command
> regenerates every reported table, statistic, and figure from frozen per-image outputs (18/18 checks
> pass), and a second command re-executes the recovered deployed RWTD inference pipeline from
> hash-verified assets, reproducing all 256 retained prediction masks byte-for-byte. Historical
> retraining is only partially reproducible: the training code, hyperparameters, scene counts, and
> dependency versions are archived, but the generated training-scene manifests, split membership,
> sample ordering, and random seeds are not, so the learned bundles can be retrained by the same
> procedure without being recreated bit-identically. We therefore claim exact analysis and exact
> deployed-inference reproducibility, and explicitly not exact historical retraining reproducibility.

Machine-readable form of everything above: `artifact/audits/reproducibility_three_levels.json`.
