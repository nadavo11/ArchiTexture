# Reproducibility Notebook

This is the terminal mirror of [notebooks/reproducibility.ipynb](notebooks/reproducibility.ipynb).
The notebook is unified and minimal:

1. setup
2. ArchiTexture headline table
3. live feature-clustering reproduction
4. standalone t-sweep experiment

## Goal

Show the reviewer the main ArchiTexture final numbers first, then run the live feature-clustering path on the local RWTD and STLD drops.

## Setup

Recommended terminal flow:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pip install -e scripts/feature_clustering
jupyter notebook notebooks/reproducibility.ipynb
```

The notebook includes a runnable setup cell. It installs the same requirements into the active kernel, then installs the editable feature-clustering bundle, then checks the environment in place. It does not switch kernels.

## ArchiTexture Headline Table

The first notebook section runs the proposal-bank readout script into a fresh output root under `outputs/repro_notebook/<run_id>/architexture/`, then shows:

1. the compact two-row headline table
2. the generated visuals
3. the supporting tables

| Benchmark | Evaluator / subset | mIoU | ARI |
| --- | --- | ---: | ---: |
| RWTD | official invariant, full-256 | `0.4611` | `0.6966` |
| STLD | direct foreground, all-200 | `0.6705` | `0.7249` |

The helper behind that section is:

```bash
python scripts/repro/proposal_bank_readout.py \
  --output-root outputs/repro_notebook/<run_id>/architexture
```

It writes fresh tables, copies the paper figures into the run root, and emits a small manifest for the run.

## Feature Clustering

The second notebook section runs by default and writes fresh outputs under:

- `outputs/repro_notebook/<run_id>/feature_clustering/table_1`
- `outputs/repro_notebook/<run_id>/feature_clustering/figure_2`

The commands are:

```bash
python scripts/feature_clustering/repro_table_1.py \
  --output-root outputs/repro_notebook/<run_id>/feature_clustering/table_1 \
  --rwtd-root datasets/RWTD \
  --stld-root datasets/STLD

python scripts/feature_clustering/repro_figure_2.py \
  --output-root outputs/repro_notebook/<run_id>/feature_clustering/figure_2 \
  --rwtd-root datasets/RWTD \
  --stld-root datasets/STLD \
  --examples-per-dataset 3
```

The notebook then displays the fresh `table_1.csv` summary and the generated Figure 2-style panels.

## Standalone t-Sweep

The final live section in the notebook replays the standalone ControlNet `t` sweep with the bundled checkpoint and texture pool.

It writes a fresh export tree under:

- `outputs/repro_notebook/<run_id>/standalone_t_sweep_smoke`

The notebook uses the same row seeds and `t` values as the standalone bundle demo:

```bash
python scripts/standalone_t_sweep_bundle/run_t_sweep.py \
  --output_path outputs/repro_notebook/<run_id>/standalone_t_sweep_smoke \
  --row_seeds 1,3,6,14 \
  --t_values 100,189,278,367,456,544,633,722,811,900 \
  --controlnet_path scripts/standalone_t_sweep_bundle/controlnet_rwtd_checkpoints/controlnet-500 \
  --texture_pool_dir scripts/standalone_t_sweep_bundle/dtd_selected \
  --device cuda \
  --dtype fp16 \
  --use_perlin
```

The section renders the resulting 4-row by 11-column image grid inline, with one hard-stitched column and ten `t` samples per row.

## Troubleshooting

- Missing `datasets/RWTD` or `datasets/STLD`
  - Mount the local drops before running the feature-clustering section.
- Missing the base diffusion model `runwayml/stable-diffusion-v1-5`
  - Let the notebook fetch it once with network access, or prepopulate the Hugging Face cache before running the t-sweep section.
- If the active kernel is not the environment you want, restart Jupyter from the intended virtual environment.
- Missing proposal-bank artifact trees
  - The ArchiTexture helper mirrors the paper readout from the local `paper/` tables and figures in this checkout, so it does not depend on the heavyweight final-round artifact tree.
- Missing feature-clustering imports such as `einops`
  - Re-run the setup cell. It installs both the top-level repo and the editable `scripts/feature_clustering` bundle.

## Notes

- The setup cell installs requirements into the active kernel. If you prefer a separate virtual environment, create `.venv` first and launch Jupyter from that environment.
- The ArchiTexture section runs the readout helper first, then renders the headline table, visuals, and supporting tables from the fresh run root.
- All outputs are written under `outputs/repro_notebook/<run_id>/`. The notebook reads only from the fresh run tree it just created.
