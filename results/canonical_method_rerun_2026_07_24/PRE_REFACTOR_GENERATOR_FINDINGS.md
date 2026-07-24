# Pre-refactor synthetic-generator / split provenance — findings

**Branch:** `rebuttal/canonical-method-rerun` · **Date:** 2026-07-24
**Scope:** bounded source-archaeology + behavioral fingerprinting for the v6/v8 calibration
divergence. No training was run (stopping rule triggered — see §5).

The encoder hypothesis is **closed** (prior work): Swin-B did not improve fidelity; ConvNeXt-Tiny
was equal-or-closer on all four bundles. This investigation tested the remaining hypothesis —
that the historical v6/v8 bundles were trained with **pre-refactor synthetic generation / target
construction / split logic** that differs from the released implementation.

---

## 1. Phase 1 — source archaeology (exhaustive, read-only)

| Source searched | Result |
|---|---|
| git: all branches, tags, reflog, stashes, `fsck --unreachable --dangling` | Refactor **predates all history**. `_compose_synthetic` first appears already `cfg`-based in the earliest commit `7a209d12` (2026-04-17). Repo was cloned at `68e16d3a` (2026-04-30). No pre-refactor blob exists. |
| Remote branch `origin/codex/two-route-framing-sync` | Only paper-framing/doc commits; no generator changes. |
| All 4 on-disk source copies (`texturesam_v2/`, `release_staging/…`, `code_release/…`, anonymized snapshot) | `_compose_synthetic` is `cfg`-based and **byte-identical** in every copy. The top-level `texturesam_v2/` v4/v6 still carry the *broken* old call-site kwargs (`image_size=/min_regions=/max_regions=`) — i.e. the historical call sites were **never migrated**; the generator body they targeted is gone. |
| Bytecode `__pycache__/*.cpython-310.pyc` and `.cpython-313.pyc` | **Not stale** — stored source-mtime/size exactly match the current `.py`. Both were compiled from the current post-refactor source. No pre-refactor bytecode to decompile. |
| Archives (`ptd.zip`, release zips, croissant), notebooks, W&B dirs | No pre-refactor generator source. |
| Surviving metrics JSONs (v3/v4/v6/v8/learned) | Record outcomes + `num_samples_generated` only. **No config** (regions/frags/val_fraction/seed). |
| Runner `scripts/run_strict_ptd_v8_partition.py` | Hardcodes `--synthetic-image-size 256`, encoder default **`ptd_convnext_tiny.pt`**, seed 1337 — all of which the reconstruction already matched. |
| Docs (`experimental_settings_hyperparameters.md`, `SUPPLEMENT_CONFIG_TABLE.md`) | Confirm image 256, seed 1337, v8 groups=160, iter=520. **No historical region/candidate params** beyond current source defaults. |

**Phase-1 verdict: no exact or strongly-evidenced pre-refactor generator was recovered.**
The `_compose_synthetic` refactor (explicit kwargs → `cfg`) happened before the repository's
recorded history began, and no source, bytecode, git object, or config snapshot preserves the
pre-refactor body or the exact historical training config.

---

## 2. Phase 2 — behavioral fingerprinting (from surviving metrics; no training)

Because no historical generator was recovered, a genuine "run recovered vs run current" comparison
is impossible (running an *invented* historical generator is forbidden by the stopping rule).
Instead the surviving original bundle metrics were compared against the ConvNeXt matched-count
reconstruction. **Candidate/example counts are a deterministic fingerprint of the generator +
candidate-construction + split.** Full table: `generator_version_comparison.csv`.

### Key result — the divergence is generator-localized and v8-specific

| Bundle | generator used | candidate-count fidelity vs historical | threshold/task fidelity |
|---|---|---|---|
| **v3** | `_compose_synthetic` | **faithful** (pair 18190→18159, <0.2%) | faithful |
| **v4** | `_compose_synthetic` | **faithful** (train 1734→1678, ~3%) | selector exact |
| **v6** | `_compose_synthetic` | **faithful** (train_cls 13792→13806, <0.1%) | thresholds diverge (0.35→0.65; τ_area 0.04→0.08) |
| **v8** | `_compose_synthetic_target_union` | **DIVERGES** (train_cls 1026→703 = 0.68×; train_reg 1484→940 = 0.63×) | task far easier (val IoU 0.840→0.997) |

Two things fall out cleanly:

1. **The `_compose_synthetic` refactor did NOT change generator behavior.** v3/v4/v6 all use it and
   reproduce historical candidate counts to within ≤3% (v6 to within **0.1%**). So the refactor is
   *not* the cause of any divergence. v6's residual gap is **threshold-selection only** — the
   candidate population is faithful; only the selector/τ_area calibration constants land differently
   (a downstream scorer-calibration effect, not a supervision-generation effect).

2. **v8 is the sole real generator divergence, and v8 does not use `_compose_synthetic`.** v8 uses
   its own composer `_compose_synthetic_target_union`, which is **byte-identical** in the checkout.
   Yet at identical `num_samples=160`, identical seed 1337, identical 256px, identical val split
   (40 val groups — `val_fraction` matches exactly), identical (ConvNeXt) encoder, it produces
   **~32–37% fewer candidate examples per scene** and a **far easier** partition task
   (val IoU 0.997 / MAE 0.002 vs historical 0.840 / 0.127).

### Why v8 diverges despite byte-identical code

v8's per-scene candidate count is driven by seed-consuming RNG draws (`n_regions ∈ [min_regions,
max_regions]`, fragmentation counts, and stochastic hard-negative branches) plus data-size-dependent
draws (`rng.choice(cls_ids, …)`, `entries[rng.integers(0, len(entries))]`). With the code and seed
fixed, the only inputs that can shift the count are:

- **(a) historical v8 config values** (e.g. `max_regions`, `max_candidates_per_sample`,
  `multi_target_prob`) different from the current source defaults — **not recorded anywhere**; or
- **(b) a different PTD manifest ordering/length** feeding the data-size-dependent RNG draws, which
  cascades the entire RNG stream (the historical manifest ordering is not preserved; one zero-byte
  image was repaired out — see `DATA_REPAIR.md`); or
- **(c) the historical v3-merge bundle** (a dependency of v8 candidate enumeration), which is
  missing and was substituted by the reconstruction's v3 bundle.

A **~32–37% larger, harder candidate population historically** is exactly the signature that would
push val IoU from 0.997 down to 0.840. But **which of (a)/(b)/(c) is responsible is not recoverable**:
the config was never logged, the pre-refactor code is gone, and the exact historical manifest/v3
bundle are absent.

---

## 3. Encoder cross-check (independent confirmation)

Archaeology independently corroborates the closed encoder hypothesis: the v8 runner's default
encoder is `ptd_convnext_tiny.pt`, and candidate counts are RNG/config-driven and **encoder-
independent** — so the v8 candidate-count divergence *cannot* be an encoder effect. This is fully
consistent with the earlier Swin-B ablation (Swin-B moved v8 the wrong way, to IoU 1.0).

---

## 4. Phase 2 deliverables

- `generator_version_comparison.csv` — full historical-vs-reconstruction fingerprint (this file's basis).
- `generator_examples/` — **intentionally empty**: producing historical-vs-current side-by-side
  scene renders would require running a recovered historical generator, which was not recovered;
  fabricating one is barred by the stopping rule. The behavioral comparison is therefore reported
  numerically (candidate counts) rather than visually.
- Recovered source / patch — **none exists to recover** (see §1).
- Source commit/hash evidence — earliest and only generator commit is `7a209d12` (already refactored);
  reconstruction bundle hashes in `bundle_hashes.txt`.

---

## 5. Stopping rule — TRIGGERED. Phase 3 NOT run.

> "If no exact or strongly-evidenced pre-refactor generator is recovered, do not invent one and do
> not perform parameter sweeps."

No pre-refactor generator was recovered. Therefore the conditional Phase-3 matched-count v6/v8
reconstruction was **not** run, and **no parameter sweep** over `max_regions` /
`max_candidates_per_sample` / manifest orderings was performed. Doing so would be fitting invented
supervision to a target metric — precisely what the rule forbids.

**Conclusion (verbatim, per instruction):**

> The retained snapshot does not preserve the exact historical synthetic-supervision implementation
> required to reproduce v6/v8 calibration. Encoder identity was tested and does not explain the
> discrepancy.

Refinement from this investigation: the `_compose_synthetic` generator (v3/v4/v6) **is** faithfully
preserved (candidate counts reproduce to ≤3%); v6's residual gap is threshold-calibration only. The
single genuine generator-level divergence is **v8**, whose byte-identical composer nonetheless
produces a materially smaller/easier candidate population under the retained manifest + config +
v3-dependency — and the specific historical input (config values, manifest ordering, or v3 bundle)
that produced the harder historical population is not recoverable from this snapshot.

---

## 6. Manuscript-correction recommendation (updated)

1. **Do not present the reconstructed v8 partition metrics (val IoU ~0.997 / MAE ~0.002) as
   reproducing the historical v8 sub-component metrics (0.840 / 0.127).** They do not, and the cause
   is a non-recoverable difference in historical v8 synthetic supervision (candidate population),
   **not** the encoder and **not** the `_compose_synthetic` refactor.
2. **The v8 partition selector's PTD-internal val numbers should be reported as historical values
   that the released code cannot regenerate**, with a provenance note that the exact v8 candidate-
   generation config / input manifest used for the shipped bundle was not retained.
3. **v3/v4/v6 candidate generation is reproducible** from the released code (counts match to ≤3%);
   only v6's selector/τ_area *calibration constants* differ and should be treated as
   threshold-selection sensitivity, not a supervision difference.
4. **Encoder claims:** keep ConvNeXt-Tiny as the working reconstruction encoder; make **no** Swin-B
   canonical-encoder claim for the reconstructed bundles. (The *deployed RWTD headline stack* is
   separately documented as `swinb_pre_ring` + `ptd_learned_swinb_pre_ring` + dense rescue — a
   different sub-component from the v8 partition selector examined here.)
5. **No headline dataset number is affected by this file**: end-to-end RWTD/STLD/etc. validation was
   never run here (needs the absent proposal bank). This investigation concerns only the internal
   faithfulness of the reconstructed learned sub-components.
