# Questions For Gal

## Q1. Which interpreter/environment launched the final acute release run on 2026-03-09?

- Why it matters: upgrades the recovered acute command from `STRONGLY SUPPORTED` to `PROVEN`.
- Files searched:
  - `~/.bash_history`
  - `~/.python_history`
  - `~/.config/Code/User`
  - `~/.local/share/JetBrains`
  - `TextureSAM-v2/reports/release_swinb_full256_audit/**`
- Evidence found:
  - `margin_guard_sweep_swin256/margin_0p0/summary.json` records `ptd_device: cuda`.
  - Current base env records `torch 2.5.1+cpu`.
  - `openworldsam` records CUDA-capable `torch 2.5.1+cu121`.
  - Smoke reruns under `openworldsam` reproduced archived acute outputs.
- Exact answer needed: the actual launch prefix, for example `conda run -n openworldsam python`, `<HOME>`, or another interpreter path.

## Q2. What created `reports/margin_guard_sweep_swin256/margin_0p0`?

- Why it matters: the final acute release summary labels this as `v9_masks_root`, but the recovered files show it is byte-identical to the Stage-A Swin-B core.
- Files searched:
  - `TextureSAM-v2/scripts/*margin*`
  - `TextureSAM-v2/scripts/run_strict_ptd_v11_dense_rescue.py`
  - `TextureSAM-v2/reports/margin_guard_sweep_swin256/*`
- Evidence found:
  - `margin_guard_sweep_swin256/margin_0p0/masks` is byte-identical to `encoder_stageA_timm_full256/swinb_pre_ring/masks`.
  - `margin_guard_sweep_swin256/margin_0p0/summary.json` is byte-identical to `encoder_stageA_timm_full256/swinb_pre_ring/summary.json`.
- Exact answer needed: the script or manual copy step that created `margin_guard_sweep_swin256/margin_0p0`, and whether the aliasing was intentional.

## Q3. Is there any retained launch log, tmux scrollback, notebook, or note containing the literal acute release command?

- Why it matters: the retained summaries reconstruct the command arguments, but no artifact yet preserves the literal argv line.
- Files searched:
  - histories and IDE state above
  - `tmp/tmp.I2lmZijn1o/ArchiTexture/results/*`
  - `TextureSAM-v2/reports/**/*log`
  - `TextureSAM-v2/reports/**/*md`
- Evidence found:
  - downstream analysis commands are retained
  - wrapper templates are retained
  - no literal acute release launch line was found
- Exact answer needed: the path or medium, if any, where the acute release command was saved.

## Q4. Where are the acute and Stage-A synthetic-scene manifests or cached training pair lists?

- Why it matters: the trained bundles are recovered, but exact training-data construction is still only partially evidenced by metrics JSONs and code.
- Files searched:
  - `TextureSAM-v2/artifacts`
  - `TextureSAM-v2/reports`
  - `TextureSAM-v2/experiments`
  - manifest/synthetic/scene/train/val searches recorded in `SEARCH_LEDGER.csv`
- Evidence found:
  - metrics JSONs expose scene counts and pair counts
  - PTD experiment trees exist
  - no acute-specific cached pair manifest has been conclusively linked yet
- Exact answer needed: the exact path(s) for the synthetic scene manifests, pair manifests, or cached acute/Stage-A training banks, if they still exist.

## Q5. Did `<HOME>` previously exist as a git clone elsewhere on this machine?

- Why it matters: the live deployment tree is not a git repo, so script hashes are recovered but a commit hash is not.
- Files searched:
  - `find ~ -maxdepth 4 -type d -name .git`
  - repo remotes, reflogs, stashes, worktrees in retained git repos
- Evidence found:
  - no retained git repo tracks `run_texturesam2_acute_learned_rescue.py`
  - the deployment tree appears to be a live untracked working copy plus mirrored snapshots
- Exact answer needed: an older clone path, remote URL, or archived `.git` bundle, if one existed.
