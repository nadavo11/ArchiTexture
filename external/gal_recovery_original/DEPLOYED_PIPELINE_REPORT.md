# Deployed Pipeline Report

## Current Verdict

Interim status: runnable deployed-inference package recovered; full-set sandbox rerun in progress under `REPRODUCTION_ATTEMPT/full256_candidate`.

## Key Findings

1. The final acute release does **not** sit on the retained `strict_ptd_v9_v7_v8_gate` mask output.
   - `strict_ptd_v9_v7v8_on_official0p3/strict_ptd_v9_v7_v8_gate/masks` and `margin_guard_sweep_swin256/margin_0p0/masks` are pixel-identical on only `112/256` images.
   - The final release summary’s `v9_*` metrics (`0.7457527132045461`, `0.6591690477302248`) match the Stage-A Swin-B release, not the strict v9 gate summary.

2. The final acute release core is hash-linked to the Stage-A Swin-B release.
   - `encoder_stageA_timm_full256/swinb_pre_ring/masks` and `margin_guard_sweep_swin256/margin_0p0/masks` are byte-identical on all `256/256` masks.
   - Their `summary.json` files are also byte-identical with SHA-256 `18be17accf482591f79d2ba73f6280a584d420720142d843926941ec2b3c7a53`.

3. The dense repair bank used by the final acute release is the fixed multibank prompt bank.
   - Path: `<HOME>`
   - Coverage: `256` images, `9740` masks, `29-51` proposals/image, mean `38.046875`
   - Content-manifest digest: `bbee5007889dd274855a63be33c52a561cbae9152e4e766750458acd0530224c`

4. The acute repair stage is retained as a runnable, hash-linked bundle and script.
   - Runner: `run_texturesam2_acute_learned_rescue.py`
   - Runner SHA-256: `2b27ccfdffc1de5958c92b441fb49a09575f64697ad19346ad30cac169802092`
   - Acute bundle: `ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl`
   - Acute bundle SHA-256: `24855a18aac55271fd6dbc9e3da96784e09a0222fe44d5a10793ee479add13cd`

5. The final acute release changes exactly `21` images relative to the recovered Stage-A core alias.
   - `235/256` final masks are byte-identical to the core.
   - `21/256` are different and correspond to `source=acute_learned_rescue`.

## Recovered Deployed Chain

### Core Stage

- Recovered deployed core output:
  - `<HOME>`
- Alias used by final acute release:
  - `<HOME>`
- Core summary SHA-256:
  - `18be17accf482591f79d2ba73f6280a584d420720142d843926941ec2b3c7a53`
- Core artifact manifest:
  - `<HOME>`

### Dense Repair Inputs

- Recovered deployed dense bank:
  - `<HOME>`
- Proposal-source composition:
  - `vlm_freeform_rwtd_v5_qwen3_multiscale_attr`: `6624`
  - `ow_calibrated_dtd_run1`: `1533`
  - `vlm_freeform_rwtd_v4_qwen3`: `554`
  - `vlm_freeform_rwtd_v2`: `524`
  - `vlm_freeform_rwtd_v3_scan`: `505`

### Acute Repair Stage

- Runner:
  - `<HOME>`
- Acute bundle:
  - `<HOME>`
- Referenced supporting bundles recovered from the live artifacts:
  - `ptd_v4_set_bundle_sanitized.pkl` SHA-256 `ae7b6cf59632d8c999677690b56fcb56f2c4f5bde51835b4bcb87046c07660e1`
  - `ptd_v6_coverage_bundle_sanitized.pkl` SHA-256 `5eae5a3b34c22fceae76837aa8983e0954d9663c8854eabf639c9d51acf90966`
  - `ptd_v8_partition_bundle_sanitized_cuda.pkl` SHA-256 `ae8bfebf47d3a7e7c2f9a7cdb8dc050753d226a8fe56d3273273e83f4730262c`

### Final Outputs

- Final acute masks:
  - `<HOME>`
- Final acute summary:
  - SHA-256 `82653c2ce9433627b6fad89db2f4306a76c724078724834afeef0a5cab9b35cf`
- Final acute per-image CSV:
  - SHA-256 `1936b0fb3affa988141e9f5de552f329c2d415bc828eda3c654b32b61fa85958`

## Bundle And Threshold Recovery

Recovered exact training/selection hyperparameters from metrics JSONs, summaries, code, and pickle-safe string probes:

- Stage-A learned bundle:
  - SHA-256 `a7cbaf62e359f432a104750936db7ad805e992dfc0112fd5d2f6b526b05e0aed`
  - `pair_threshold = 0.44`
  - `num_samples_generated = 480`
- Acute bundle:
  - `decision_architecture = candidate_cls`
  - `gain_positive_margin = 0.03`
  - `safe_min_ari_gain = 0.0`
  - `ari_gain_weight = 0.25`
  - `train_core_mode = repair_mix`
  - `label_mode = oracle_safe_winner`
  - `repair_core_prob = 0.85`
  - `wrong_side_area_ratio_min = 0.35`
  - `wrong_side_area_ratio_max = 2.8`
  - `wrong_side_dilate_ksize = 9`
  - `wrong_side_negatives_per_sample = 3`
- Supporting bundle thresholds:
  - v4 `selector_threshold = 0.30`
  - v6 `selector_threshold = 0.35`, `coverage_tau_area = 0.04`, `coverage_tau_cov = 0.08`
  - v8 `selector_threshold = 0.41`, `coverage_tau_area = 0.03`, `coverage_tau_cov = 0.08`, `separation_tau = 0.3`

Exact feature-definition line captures are preserved under:

- `RECOVERED_ASSETS/search/ptd_learned_feature_lines.txt`
- `RECOVERED_ASSETS/search/ptd_v4_candidate_feature_lines.txt`
- `RECOVERED_ASSETS/search/ptd_v6_candidate_feature_lines.txt`
- `RECOVERED_ASSETS/search/ptd_v8_candidate_feature_lines.txt`
- `RECOVERED_ASSETS/search/acute_pair_choice_feature_lines.txt`
- `RECOVERED_ASSETS/search/acute_gate_triage_feature_lines.txt`

## Evaluator Parity

Recovered metric families are not interchangeable:

- Stage-A / acute internal summaries report partition-invariant foreground metrics:
  - `v2_miou`, `v2_ari`, `acute_miou`, `acute_ari`
- Official RWTD exports report imported no-aggregation metrics:
  - `overall_average_iou`
  - `overall_average_rand_index`

Therefore:

- `0.7457527132045461` is the Stage-A partition-invariant core mIoU.
- `0.7641839986254058` is the final acute partition-invariant mIoU.
- `0.45426016312202716` is the official no-aggregation IoU for the Stage-A release export on full-256.

Directly comparing those numbers without metric-family alignment is invalid.

## Confidence By Asset

- Stage-A Swin-B core masks: `PROVEN`
- `margin_guard_sweep_swin256/margin_0p0` alias: `PROVEN`
- Dense multibank prompt bank: `PROVEN`
- Acute bundle file: `PROVEN`
- Acute final output directory: `PROVEN`
- Literal acute release launch line: `UNLINKED`
- Exact acute release interpreter/env: `STRONGLY SUPPORTED`
- Acute/Stage-A training manifests: `UNLINKED`

## Reproduction Status

- `smoke448`: complete
  - produced mask `448.png` is byte-identical to archived final output
  - produced per-image row matches exactly
- `smoke10`: complete
  - all 10 reproduced masks are byte-identical to archived final outputs
  - small last-bit float serialization drift remains in a few probability fields on 4 rows
- `full256_candidate`: running at the time this report was first written; final result will be added after completion

## Completion Matrix

| Component | Recovered | Exact deployed | Hash-linked | Reproduces archived output | Notes |
| --- | --- | --- | --- | --- | --- |
| Acute runner code | yes | yes | yes | smoke yes | Git commit missing; script hash retained |
| Stage-A core bundle (`ptd_learned_swinb_pre_ring.pkl`) | yes | yes | yes | yes | Linked through `release_swinb_pre_ring_non_tweaked/release_manifest.json` |
| Stage-A encoder (`ptd_encoder_swinb_pre_ring.pt`) | yes | yes | yes | yes | Same hash in both release manifests |
| Dense multibank prompt bank | yes | yes | yes | yes | Used in smoke reruns |
| Deployed core mask root | yes | yes | yes | yes | `margin_0p0` alias proven identical to Stage-A Swin-B masks |
| Strict v4/v6/v7/v8/v9 mask chain | yes | no | no | n/a | Retained, but not the final deployed acute core |
| Acute bundle | yes | yes | yes | yes | Byte-identical smoke outputs |
| Acute supporting v4/v6/v8 bundles | yes | yes | yes | yes | Linked by embedded paths in acute bundle and smoke reruns |
| Exact literal acute launch line | partial | no | no | yes | Reconstructed command is only `STRONGLY SUPPORTED` |
| Exact acute runtime environment provenance | partial | no | no | yes | `openworldsam` reproduces outputs, but release-local env dump missing |
| Acute training manifests | partial | no | no | n/a | Counts and policy recovered; exact scene/pair manifests not yet linked |
| Stage-A training manifests | partial | no | no | n/a | Metrics recovered; exact pair manifests not yet linked |
| Final acute predictions | yes | yes | yes | yes | Archived outputs retained |
| Evaluator outputs | yes | yes | yes | yes | Both partition-invariant and official no-aggregation artifacts retained |
