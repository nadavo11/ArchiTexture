# Missing Assets

This file lists only items not yet recovered as `PROVEN` artifacts.

## Exact git commit for `<HOME>`

- Expected filename/type: git commit SHA or retained `.git` metadata
- Role: exact code revision provenance
- Paths/repos/histories searched:
  - `RECOVERED_ASSETS/repos/*`
  - `RECOVERED_ASSETS/machine_inventory/repos/find_home_git_dirs.txt`
  - repo reflogs/stashes/worktrees in retained git repos
- Evidence:
  - `<HOME>` is not a git repo
  - no retained git repo tracks `run_texturesam2_acute_learned_rescue.py`
- Status: `NEVER FOUND`
- Gal answer required: helpful but not strictly required for runnable inference reproduction
- Exact reproduction blocked: no for runnable artifact replay; yes for git-level provenance

## Literal acute release launch line

- Expected filename/type: shell history entry, tmux log, IDE run config, or report-local launch log
- Role: prove the exact deployed argv and interpreter
- Paths searched:
  - `~/.bash_history`
  - `~/.python_history`
  - `~/.config/Code/User`
  - `~/.local/share/JetBrains`
  - `TextureSAM-v2/reports/**`
  - `/tmp/tmp.I2lmZijn1o/ArchiTexture/results/**`
- Evidence:
  - wrapper templates were recovered
  - release summary preserves the argument values
  - no retained artifact preserves the literal launch line
- Status: `NEVER FOUND`
- Gal answer required: yes to upgrade `STRONGLY SUPPORTED` to `PROVEN`
- Exact reproduction blocked: no, because the recovered arguments are sufficient for rerun

## Acute release environment snapshot with direct linkage

- Expected filename/type: release-local env dump, `pip freeze`, `conda env export`, or launch log
- Role: prove the exact interpreter and package set used by the final acute run
- Paths searched:
  - report trees under `TextureSAM-v2/reports`
  - conda histories and dist-info mtimes under `<HOME>`
  - shell/IDE history locations above
- Evidence:
  - Stage-A/margin summaries require CUDA
  - current base env is CPU-only
  - `openworldsam` is CUDA-capable and reproduces retained masks
- Status: `RECOVERED BUT UNLINKED`
- Gal answer required: yes to prove the release interpreter
- Exact reproduction blocked: no for functional rerun; yes for exact env provenance

## Stage-A core launch command and log

- Expected filename/type: launch script, stdout log, or shell-history entry for `encoder_stageA_timm_full256/swinb_pre_ring`
- Role: exact provenance for the pre-acute core
- Paths searched:
  - `TextureSAM-v2/reports/encoder_stageA_timm_full256/**`
  - shell/IDE history locations
  - repo/worktree searches
- Evidence:
  - masks and summaries are recovered
  - `release_swinb_pre_ring_non_tweaked/release_manifest.json` hashes the Stage-A artifacts
  - no literal launch command recovered
- Status: `NEVER FOUND`
- Gal answer required: helpful
- Exact reproduction blocked: no, because the Stage-A output masks are recovered

## Acute training scene manifests / pair manifests

- Expected filename/type: manifest JSON/CSV/PKL for the `256` synthetic acute samples and the `2223/564` train/val pairs
- Role: exact training-data construction provenance
- Paths searched:
  - `TextureSAM-v2/artifacts`
  - `TextureSAM-v2/reports`
  - `TextureSAM-v2/experiments`
  - manifest/synthetic/scene searches in `SEARCH_LEDGER.csv`
- Evidence:
  - metrics JSON records counts and training policy
  - code records feature formulas and thresholds
  - no acute-linked cached pair manifest has been proven
- Status: `NEVER FOUND`
- Gal answer required: yes if full training provenance is required
- Exact reproduction blocked: no for inference replay; yes for full retraining provenance

## Stage-A training pair manifests for `ptd_learned_swinb_pre_ring.pkl`

- Expected filename/type: manifest JSON/CSV/PKL for the `480` synthetic samples and `9144/1618` train/val pair sets
- Role: exact training-data construction provenance for the core selector
- Paths searched:
  - `TextureSAM-v2/artifacts`
  - `TextureSAM-v2/reports/encoder_stageA_*`
  - `TextureSAM-v2/experiments`
- Evidence:
  - metrics JSON records counts and threshold
  - recovered Stage-A summary records deployed checkpoint and bundle
  - no direct pair manifest recovered
- Status: `NEVER FOUND`
- Gal answer required: yes if retraining provenance is required
- Exact reproduction blocked: no for output replay; yes for full training-data recovery

## W&B / Slurm / Kubernetes launch metadata

- Expected filename/type: W&B run metadata, Slurm scripts, or cluster job specs
- Role: external provenance
- Paths searched:
  - local report trees
  - cluster tool checks in machine inventory
- Evidence:
  - no W&B-linked release metadata found
  - no Slurm/Run:AI/Kubernetes state was available locally
- Status: `POSSIBLY EXTERNAL`
- Gal answer required: only if such metadata exists off-machine
- Exact reproduction blocked: no
