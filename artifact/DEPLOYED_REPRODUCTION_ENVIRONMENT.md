# DEPLOYED REPRODUCTION ENVIRONMENT

## Exact reproduction stack (Gal packed `openworldsam`)
Unpacked to `external/gal_env/openworldsam_reproducer` (conda-pack; `conda-unpack` run).
**Must run with `PYTHONNOUSERSITE=1`** — otherwise the user `~/.local` site-packages leak in
(torch 2.11 / timm 1.0.22) and break the Swin-B `state_dict` load.

| package | version (in-env, isolated) |
|---|---|
| python | 3.10.19 |
| torch | 2.5.1+cu121 (CUDA available) |
| scikit-learn | **1.7.2** (matches the pickled estimators) |
| timm | 0.6.13 (required for `swinb_pre_ring` state_dict) |
| numpy | 1.26.4 |
| scipy | (env) |
| opencv | (env) |
| joblib | (env) |

Hardware used for reproduction: 1× NVIDIA RTX A5000 (24 GB); host Linux 6.8.
Encoder pinned to CUDA; sklearn estimators are CPU. Original deployed device: `cuda`.

## Provenance caveat
`ENVIRONMENT_PROVENANCE.md` (handoff): this env **reproduces** the archived masks but is not a
provenance-proven snapshot of the literal original release interpreter (no release-local `pip freeze`
/ container digest survived). It is the strongest-supported deployed environment.

## Minimal replay
```bash
# validate hashes only
python reproduce_deployed_rwtd.py --config configs/deployed_rwtd.yaml --validate-only
# 10-image smoke (repaths working-copy bundle path-strings, runs, byte-compares)
python reproduce_deployed_rwtd.py --config configs/deployed_rwtd.yaml \
    --ids 134,176,183,247,25,276,293,325,337,364 --repath --compare
# full 256
python reproduce_deployed_rwtd.py --config configs/deployed_rwtd.yaml --compare
```

## Version-pinning note
The deployed pickles were written with **sklearn 1.7.2**; loading them under a different sklearn raises
`InconsistentVersionWarning` and risks invalid learned results. Always reproduce in the packed env.
