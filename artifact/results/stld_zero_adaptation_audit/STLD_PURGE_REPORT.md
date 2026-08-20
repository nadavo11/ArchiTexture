# STLD PURGE REPORT

**Verdict: `FAIL — PURGE STLD`**

This report is the output of the zero-adaptation admission audit. It records why STLD
cannot enter the paper under the stated rule, what was nevertheless verified, and every
manuscript, artifact, and documentation location that must be removed or archived.

The verdict is **methodological, not numerical**. The rows that *could* be run cleanly
came out reasonable — see `README.md`. STLD fails because a required stage of the frozen
method cannot be applied to it at all, not because the answer was inconvenient.

---

## 1. The blocking failure

**Requirement 5 — "same frozen proposal-generation method" — is unsatisfiable.**

The RWTD proposal bank is not SAM automatic mask generation. It is a 9,740-mask
prompt-style *multibank* assembled by unioning five heterogeneous VLM / OpenWorldSAM
referring-segmentation runs:

| Source run | Masks contributed |
| --- | ---: |
| `vlm_freeform_rwtd_v5_qwen3_multiscale_attr` | 6,624 |
| `ow_calibrated_dtd_run1` | 1,533 |
| `vlm_freeform_rwtd_v4_qwen3` | 554 |
| `vlm_freeform_rwtd_v2` | 524 |
| `vlm_freeform_rwtd_v3_scan` | 505 |
| **Total** | **9,740** |

Recorded in `proposal_bank/SOURCE_COUNTS.tsv` and
`proposal_bank/ORIGINAL_SYMLINK_TARGETS.tsv` of the deployed binary handoff.

Applying this generator to STLD is impossible, for four independent reasons:

1. **The generation code was never captured.** It lived in `/home/galoren/repo` and
   `/home/galoren/TextureSAM-v2`. Neither is present in this repository nor in the
   deployed handoff, whose `code/` directory contains only the acute-rescue runner and
   the `texturesam_v2` package — no VLM prompting, no OpenWorldSAM driver.
2. **The source repo has no git provenance.** `configs/MISSING_ASSETS.md` records
   `/home/galoren/TextureSAM-v2` as *not a git repo*, exact commit status **`NEVER FOUND`**.
3. **The handoff is RWTD-only.** `grep -ri stld` over the entire deployed binary handoff
   returns **zero** matches — no STLD manifest, bundle, proposal source, or predictions.
   (Independently recorded in `rebuttal/phase1/STLD_FINAL_CANONICALIZATION_REPORT.md`.)
4. **The prompts were LLM-generated per image.** Even with the code, the bank is not a
   deterministic function of the dataset.

The only in-repo builder, `build_promptstyle_multibank.py`, merely *merges* existing
prompt-mask roots. It cannot generate them.

### 1.1 Result of an exhaustive filesystem search

A full-disk search was run specifically to try to recover the generator — prompts,
prompt-generation rule, model/checkpoint/config, and commands. It did not recover it, but
it did change three things, recorded here for accuracy.

**Correction to an earlier statement in this audit.** An STLD prompt-mask root *does*
exist: `experiments/khan_synthetic_gallery_20260312/promptstyle`. An earlier draft said no
such root existed anywhere on disk; that was wrong — it was missed because the directory is
not named `*stld*`. **The directory is empty (0 files.)** Sibling banks retain payload
(`perlin_controlnet_eval_20260312/.../promptstyle_0p3` = 6,689 files;
`detexture_ade20k_eval_20260317/.../promptstyle_0p3` = 185), so the STLD bank was
specifically not retained. The conclusion is unchanged, and the correction makes the
evidence sharper: the STLD bank once existed and is now gone, rather than never having been
built.

**The authors already determined this is unrecoverable.**
`rebuttal/AUTHOR_RESPONSE_Q001-Q026.md`, **Q011 — "frozen proposal generator, checkpoint,
settings, bank hash — BLOCKED"**:

> Known: frozen **SAM2.1-small** family; merge code `build_promptstyle_multibank.py`
> (filters <16px, dedups, optional per-image cap); retained roots named
> `overnight_multibank_promptstyle_fixed` (RWTD) and
> `khan_synthetic_gallery_20260312/promptstyle` (STLD). **Not recoverable:** the bank
> directory is empty on disk, and the extraction command / AMG settings / source-root list
> / bank checksum are not in the ledger.

This predates the binary handoff. The handoff later recovered the RWTD *bank*, but never
the generator. The recovery effort's own open questions (`QUESTIONS_FOR_GAL.md` Q1–Q5) do
not even ask for the generator — it was out of scope precisely because, for RWTD, the bank
itself had been recovered.

**A partial recovery exists but does not unblock STLD.**
`external/gal_recovery_original/RECOVERED_ASSETS/code/scripts/run_v11_overnight.sh` is a
real launch script with fully explicit, reproducible SAM2.1 AMG settings: two passes
(`points_per_side 96 / pred_iou_thresh 0.70 / stability 0.05` and `64 / 0.60 / 0.00`,
`mask_threshold 0.0`, cfg `sam2.1_hiera_s.yaml`), merged with `--min-area 16`. But it builds
`overnight_multibank_promptstyle` — **not** the deployed `overnight_multibank_promptstyle_fixed`,
whose recorded composition is the five VLM/OpenWorldSAM runs. No command building the
`_fixed` variant was found in any repo, archive, log, shell history, or agent transcript.

**Reconstruction was already tried and failed.** `rebuttal/phase1/RWTD_DEPLOYED_BANK_REPORT.md`
records a rebuild ("B_mid", Path B) yielding ~42 masks/image with a wide 6–53 distribution,
against the deployed bank's 38.05 mean and bimodal 29–51 shape: **aggregate-close but not
per-image identical**. So even a best-effort reconstruction is known not to reproduce the
frozen generator.

Search scope: every mount (`/`, excluding pseudo-filesystems); all repo copies and release
stagings; `GAL_MACHINE_RECOVERY_SANITIZED` (71 files) and both `GAL_DEPLOYED_BINARY_HANDOFF`
zips (byte-identical, md5 `56847e22…`); all `.cache` archive extractions; installed
site-packages and console entry points; and 15 Codex agent transcripts. The generator's
distinctive identifiers (`infer_vlm_freeform`, `run_rwtd`, `vlm_freeform_*`,
`ow_calibrated_dtd_run1`) appear **only** in retained *logs*, never in code.

### 1.2 Author handoff of 2026-08-19 — the gap narrowed, but did not close

`STLD_RWTD_RETAINED_HANDOFF_20260819.tar.gz`, SHA-256
`a74f7ee4b825abccbfd6728e73b46a238788bce87f9155718151d4abf1508dca`. All 491 files verify
against its own `SHA256SUMS`. Text provenance is preserved under `gal_handoff_20260819/`;
the 355 STLD PNGs are gitignored and checksummed.

**The generator was recovered.** The working tree previously recorded `NEVER FOUND` is
present: `repo/scripts/run_rwtd.py`, `repo/src/texow_sam/`, and the configs. Three of the
four originally-missing items are now in hand.

- **Prompt-generation rule — recovered, and it is not free-form.** `prompt_bank.templates:
  ["areas with {w} texture"]`, words drawn from DTD + PTD vocabularies,
  `max_bank_size: 60`, `min_word_chars: 3`; inference `strategy: bank_topk_global, k: 6`.
  An earlier statement in this audit that the prompts were per-image LLM hallucinations was
  **wrong**: prompts are template-filled from a fixed calibrated word bank.
- **Models — recovered.** `Qwen/Qwen3-VL-2B-Instruct`; OpenWorldSAM
  `Open-World-SAM2-CrossAttention.yaml` + `checkpoints/model_final_refcocog.pth`.
- **Determinism — better than assumed.** `runtime.seed: 42`, `deterministic: true`,
  `qwen.temperature: 0.0`; the run logs confirm sampling flags were ignored, i.e. greedy
  decoding.
- **The `_fixed` build command — recovered and verified.** Seven source roots (the five
  known plus `vlm_freeform_rwtd_v1` and `ow_calibrated_dtd_run1_cov60`, which contributed
  zero surviving masks), default `--min-area 16`, `--max-per-image 120`, cap pruned zero.
  Its recorded result matches our bank in every statistic: 13,185 seen → **9,740 written**,
  256 images, mean **38.046875**, median 36, min 29, max 51. The deployed manifest digest
  recomputes to `bbee5007889dd274855a63be33c52a561cbae9152e4e766750458acd0530224c`, exactly
  our value. (The cover message quoted "…214c"; that is a typo in the message, not the
  artifact.)

**What still blocks a matched STLD run — precisely one thing.**
`--run_id` is only a label; `run_rwtd.py` has no run-id branching. So `vlm_freeform_rwtd_v2`,
`v3_scan`, `v4_qwen3`, and `v5_qwen3_multiscale_attr` all executed the *same* code against
the *same* config path, `configs/local_vlm_freeform.yaml`, differing only by **edits made to
that file between runs**. Only its final state survives. No per-run resolved config was
dumped (`run_summary.json` carries only `run_id`, `mode`, `prompt_strategy`, `num_images`,
`out_dir`), and the generator logs do not echo settings.

Therefore the configurations for **v2 (524 masks), v3_scan (505), and v4_qwen3 (554)** are
lost — **1,583 of 9,740 masks, 16.3% of the bank**. Also absent is the calibrated prompt-bank
output itself (`cache_dir: .../data/cache_vlm_freeform`), so even the surviving config does
not fully determine the word list without re-running calibration against DTD/PTD.

Running only the reproducible subset on STLD would produce a bank of different composition
from RWTD's — a route-specific candidate construction, which the admission rule forbids.
**Verdict unchanged: FAIL.**

### 1.3 `common-182` is a method-failure artifact, not a matched population

The handoff's STLD bank is 355 masks over **182** images, from `infer_official_0p3_p24` — a
single weak AMG pass, not the seven-run multibank, at ~1.95 masks/image against RWTD's
38.05. Its manifest (`infer_official_0p3_p24_manifest.csv`) covers all **200** images and
records **18 with `num_masks = 0`**; the remaining **182** are exactly the paper's
`common-182`.

So the population the manuscript calls the "canonical matched STLD comparison" is precisely
the set of images on which this proposal pass happened not to fail. That is a selection on
method success, and it is an independent reason the historical STLD headline should not be
retained even on its own terms.

**Consequence.** Every proposal-dependent row is unobtainable under the admission rule:
the automatic learned readout (with and without repair), the learned one-proposal
selector, and all five GT-aided availability ceilings. Substituting a different proposal
source — e.g. SAM automatic mask generation — would be an STLD-specific candidate
construction, which the rule forbids outright. It was not done.

## 2. Independent secondary failures

These would each independently block admission even if §1 were solved.

| # | Requirement | Status |
| --- | --- | --- |
| 2.1 | No STLD-specific training | **Violated by the historical route.** `paper/tables/compact_repro.tex` states the STLD route used *"Brodatz-native synthetic supervision"*. |
| 2.2 | No historical model whose training cannot be reproduced | **Violated.** `results/stld/config.yaml` records `encoder_ckpt: REDACTED/off-disk (MIQ-06)` and `learned_bundle: REDACTED/off-disk (MIQ-06)`. The STLD models do not exist. |
| 2.3 | No alternate evaluator | **Violated by every reported number.** The historical STLD evaluator is `direct_foreground_iou_ari`, not the binary-partition scorer. |
| 2.4 | Full fixed population | **Violated by every headline.** All cross-method STLD comparisons use `common-182`, not the canonical 200. |
| 2.5 | No removed stage | **Violated.** `results/stld/config.yaml`: `repair_stage: none (direct foreground)`. RWTD's deployed method includes safe repair. |
| 2.6 | No comparator special-casing | **Unavailable.** No TextureSAM STLD prediction bank is retained; the repo records that regenerating it needs an inference pipeline that is not present. |

## 3. A provenance gap found in passing (affects RWTD, not only STLD)

`scripts/feature_clustering/control_feature_probe.py` defines `FrozenSource` — the feature
extraction, pooling, and normalization for the **entire frozen-feature diagnostic, RWTD
included**. It is **not tracked in git at any commit**; it existed only as an untracked
working-tree file. It has been vendored onto this audit branch
(SHA-256 `9d62c0ec48abae21ebeb1768ee153cdf6de5dce6831dbc3890e2b8a9e4bdc9dd`) so the probe
remains reproducible.

This is reported as a finding, not fixed beyond vendoring. It should be resolved
regardless of the STLD decision.

## 4. Manuscript locations to remove or archive

### 4.1 Tables — delete outright (STLD-only, all on the legacy evaluator)

| File | Note |
| --- | --- |
| `paper/tables/stld_oracles.tex` | STLD all-200 + common-182 oracle table, direct-foreground evaluator |
| `paper/tables/stld_selector_contrast.tex` | STLD common-182 selector contrast |

### 4.2 Tables — remove the STLD rows, keep the table

| File | Rows to remove |
| --- | --- |
| `paper/tables/proposal_ablation.tex` | lines 15–19, all four `STLD common-182` rows |
| `paper/tables/descriptor_ablation.tex` | lines 14–15, `STLD common-182` and `STLD all-200` |
| `paper/tables/route_protocol.tex` | line 12, the STLD route row |
| `paper/tables/practicality.tex` | line 12, `STLD supporting route` |
| `paper/tables/bootstrap_support.tex` | line 11, `STLD common-182, sys − TextureSAM` |
| `paper/tables/compact_repro.tex` | line 8, drop the Brodatz/STLD supervision clause |

Each of these captions also references STLD or "each route's native evaluator" and must be
rewritten to describe a single-dataset result.

### 4.3 Prose

| File | Location |
| --- | --- |
| `paper/sections/07_results.tex` | line 12, the entire `\paragraph{STLD.}` |
| `paper/sections/01_intro.tex` | line 24, the "canonical common-182 STLD comparison" contribution claim |
| `paper/sections/03_problem_formulation.tex` | line 24, the STLD dataset sentence |
| `paper/sections/02_related_work.tex` | STLD mentions |
| `paper/sections/08_discussion_limitations.tex` | route-specific limitation wording that presumes the STLD route |
| `paper/appendix.tex` | lines 86–100, `\section{STLD Supporting Oracle Analysis}` and `\label{app:stld_support}` entire; plus the STLD clause in the line-40 caption |

Removing `app:stld_support` requires clearing the `\ref` to it in `paper/appendix.tex:89`
and the results-section pointer.

### 4.4 Figures

| Asset | Action |
| --- | --- |
| `paper/figures/fig_stld_case_gallery.png` | remove; referenced only at `paper/appendix.tex:95` |
| `appendix_assets/fig_stld_case_gallery.png` | archive |
| `paper/scripts/build_appendix_assets.py` | drop the STLD gallery build step |

### 4.5 Documentation

| File | Action |
| --- | --- |
| `docs/ARTIFACT_MAP.md` | line 12, remove the `STLD covered-182 mIoU=0.7195 / ARI=0.7791` claim |
| `docs/reproducibility_verification.md` | line 18, remove the STLD verification row |
| `docs/README.md` | lines 28–29, remove the `0.6705 / 0.7249` check |
| `docs/contradiction_resolution.md` | remove STLD entries |
| `docs/experimental_settings_hyperparameters.md` | remove the STLD route settings |
| `notebooks/reproducibility.ipynb` | remove STLD cells |
| `README.md`, `REPRODUCIBILITY.md` | remove STLD claims |

### 4.6 Result artifacts — archive, never delete

Move under an explicitly legacy path (e.g. `artifact/results/archive_legacy_stld/`) so the
paper-generation pipeline cannot read them, while provenance is preserved:

- `results/stld/` (`verified_summary.json`, `verified_manifest.csv`, `config.yaml`, `provenance.md`)
- `outputs/stld_direct_eval_bundle_rerun/`
- `results/unified_stage_a_4datasets/stld/`
- `scripts/eval_stld_direct.py`, `scripts/eval_stld_maskbank.py`, `scripts/build_stld_proposal_oracles.py`
- the corresponding `release_staging/` copies
- `rebuttal/phase1/STLD_FINAL_CANONICALIZATION_REPORT.md` (keep as the historical record)

## 5. Legacy number classification

Every historical STLD value found in the repository is **legacy / superseded**. None was
reproduced under the zero-adaptation unified route, because the route that produced them
cannot be run.

| Value | Meaning | Locations | Class |
| --- | --- | --- | --- |
| `0.7196 / 0.7731` | learned one-proposal selector, common-182, direct-foreground | `appendix.tex:89`, `proposal_ablation.tex:18`, `stld_oracles.tex:11`, `stld_selector_contrast.tex:9`, `07_results.tex:12` | **LEGACY** |
| `0.7195 / 0.7791` | system final, common-182, direct-foreground | `proposal_ablation.tex:19`, `stld_oracles.tex:10`, `stld_selector_contrast.tex:9`, `descriptor_ablation.tex:14`, `docs/reproducibility_verification.md:18`, `docs/ARTIFACT_MAP.md:12` | **LEGACY** |
| `0.6548 / 0.7036` | learned selector, all-200, direct-foreground | `stld_oracles.tex:11`, `results/stld/verified_summary.json`, `results/stld/provenance.md` | **LEGACY** |
| `0.6705 / 0.7249` | system final, all-200, direct-foreground | `stld_oracles.tex:10`, `descriptor_ablation.tex:15`, `docs/README.md:28-29` | **LEGACY** |
| `0.5140 / 0.7526` | TextureSAM comparator, common-182 | `07_results.tex:12` | **LEGACY** |
| all-200 / common-182 tables | dual-population presentation | `stld_oracles.tex`, `descriptor_ablation.tex` | **LEGACY** |

Additional legacy STLD values found and classified the same way:
`0.2543 / 0.1731` (proposal union), `0.3680 / 0.3987` (handcrafted consolidation),
`0.3757 / 0.4085` (PTD heuristic) in `proposal_ablation.tex:15-17`;
`0.7045 / 0.7808` and `0.6698 / 0.7740` in `descriptor_ablation.tex:14`;
`0.6570 / 0.7265` and `0.6253 / 0.7203` in `descriptor_ablation.tex:15`;
`+0.2055` / `+0.0265` paired intervals in `bootstrap_support.tex:11`;
`1.78 / 2.32` runtime figures in `practicality.tex:12`.

Matches for these numeric strings inside unrelated per-image CSVs (e.g.
`artifact/figure_campaign*/**/candidates.csv`, `results/**/per_image.csv`) are coincidental
float substrings, not STLD results, and require no action.

## 6. What was verified and may be reused

The audit is not wasted. These are established facts, independent of the STLD decision:

- The unified evaluator is **dataset-agnostic after a one-line change** and reproduces
  every official RWTD row **byte-identically**.
- STLD ground truth is structurally identical to RWTD ground truth and needs **no**
  conversion — the released `load_gt_masks_as_instances` reads it directly.
- The frozen-feature diagnostic runs on STLD unchanged, and the resulting numbers are in
  `README.md`. They are recorded as an audit finding and are **not paper-facing** under
  this verdict.
