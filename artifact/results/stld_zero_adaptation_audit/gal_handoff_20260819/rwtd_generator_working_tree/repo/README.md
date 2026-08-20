# TexOW-SAM: Training-Free Texture Region Segmentation + Texture Edges (RWTD/Kaust256)

This repository implements a **training-free** pipeline for texture-defined segmentation and texture-boundary edge extraction, with final evaluation on **RWTD / Kaust256**.

The core idea is to make OpenWorldSAM ground texture language reliably by calibrating prompts offline on DTD/PTD, then running RWTD inference with a restricted, calibrated prompt bank.

## What is implemented

### Mode 1 (recommended)
1. Build a calibrated texture prompt bank from DTD + PTD:
   - candidate texture words x templates
   - OpenWorldSAM grounding coverage + augmentation stability scoring
   - keep only stable, non-degenerate prompts
2. RWTD inference:
   - select top-K calibrated prompts (global bank strategy, default)
   - run OpenWorldSAM per prompt
   - merge masks -> label map -> refine -> edges
3. RWTD evaluation:
   - IoU(pred, gt)
   - IoU(pred, 1-gt)
   - robust inversion score = max above
   - greedy multi-segment aggregation (also against inverted GT)

### Mode 2 (ablation)
- VLM-guided prompting (optional):
  - free-form texture phrases from optional VLM helper
  - normalize + map to calibrated bank words (CLIP/TF-IDF helper)
  - only bank-constrained prompts are passed to OpenWorldSAM

### Baseline-1 (required ablation)
- **Multi-K consensus edges** (no OpenWorldSAM):
  - superpixel features
  - KMeans for K=2..5
  - average boundary maps
  - threshold -> edges -> region labels -> same evaluation protocol

---

## External components and setup

### OpenWorldSAM (required for Mode 1)
Paper: `OpenWorldSAM` (arXiv:2507.05427)  
Code: `GinnyXiao/OpenWorldSAM`

This repo does **not** vendor OpenWorldSAM weights/code. You must clone/install OpenWorldSAM separately and point this config field:

```yaml
openworldsam:
  repo_submodule_or_path: "/abs/path/to/OpenWorldSAM"
```

If OpenWorldSAM API differs from wrapper assumptions, set command backend explicitly:

```yaml
openworldsam:
  infer_cmd_template: "python /abs/path/to/your_ow_infer.py --image {image} --text \"{prompt}\" --out_dir {output_dir}"
```

Supported placeholders in command template:
- `{image}`
- `{prompt}`
- `{output_dir}`
- `{output_mask}`

### RWTD / Kaust256
Paper/code context: `Scientific-Computing-Lab/TextureSAM`.  
RWTD is test-only here.

Expected layout:

```text
data/rwtd/
  images/
  masks/        # or labels/
```

### DTD + PTD
Used only for **offline prompt calibration** (no model weight updates).

- DTD: place local dataset under `data/dtd` (or configure another path)
  - expected common layout: `dtd_root/images/<class_name>/*.jpg`
- PTD: place local dataset under `data/ptd`
  - expected flexible layout: `ptd_root/<class_name>/*` or `ptd_root/images/<class_name>/*`

No auto-download is done for licensing reasons.

---

## Installation

Python 3.10+

```bash
cd /path/to/repo
pip install -e .
# or
pip install -r requirements.txt
```

Optional VLM/CLIP helpers (for Strategy-B) require `transformers` and model weights.

---

## Quickstart

### 1) Configure paths
Edit `configs/default.yaml`:

```yaml
paths:
  rwtd_root: "data/rwtd"
  dtd_root: "data/dtd"
  ptd_root: "data/ptd"

openworldsam:
  repo_submodule_or_path: "/abs/path/to/OpenWorldSAM"
```

### 2) Calibrate prompt bank

```bash
python scripts/calibrate_prompts.py --config configs/default.yaml
```

Main outputs:
- `data/cache/calibration/prompt_bank.json`
- `outputs/calibration_reports/calibration_report.csv`

### 3) Run RWTD inference (calibrated strategy)

```bash
python scripts/run_rwtd.py --config configs/default.yaml --run_id ow_calibrated
```

### 4) Evaluate RWTD

```bash
python scripts/eval_rwtd.py --config configs/default.yaml --run_id ow_calibrated
```

---

## VLM-guided prompting (optional)

If VLM dependencies/models are available:

```bash
python scripts/run_rwtd.py --config configs/default.yaml --run_id ow_vlm --prompt_strategy vlm_guided
python scripts/eval_rwtd.py --config configs/default.yaml --run_id ow_vlm
```

If unavailable, helper falls back to heuristic texture phrase proposals and still maps to the calibrated bank.

---

## Baseline run (no OpenWorldSAM)

```bash
python scripts/run_rwtd.py --config configs/default.yaml --run_id baseline_multik --mode baseline_multik
python scripts/eval_rwtd.py --config configs/default.yaml --run_id baseline_multik
```

---

## Compare runs

```bash
python scripts/eval_rwtd.py \
  --config configs/default.yaml \
  --run_id ow_calibrated \
  --compare_run_ids ow_vlm baseline_multik
```

---

## Run on arbitrary folder

```bash
python scripts/run_on_folder.py \
  --config configs/default.yaml \
  --input_dir /path/to/images \
  --out_dir outputs/folder_demo \
  --mode openworldsam \
  --prompt_strategy bank_topk_global
```

---

## Visualize one result

```bash
python scripts/visualize_one.py --config configs/default.yaml --run_id ow_calibrated --image_id rwtd_1
```

---

## Output structure

Typical run folder:

```text
outputs/rwtd_runs/<run_id>/
  masks/
  edges/
  labels_npy/
  labels_png/
  prompt_masks/
  visuals/
  explainability/
  run_summary.json
  eval_summary.json   # after eval
  rwtd_metrics.csv    # after eval
```

Explainability JSON contains:
- selected prompts
- calibration scores for selected prompts
- per-prompt mask areas
- overlap and component/merge statistics

---

## Evaluation details (RWTD)

For each image:
1. Direct binary mask score:
   - `IoU(pred, gt)`
   - `IoU(pred, 1-gt)`
   - robust inversion IoU = `max(...)`
2. Multi-segment aggregation score (if label map exists):
   - greedy add segments to maximize IoU vs GT
   - repeat vs inverted GT
   - choose best robust score

This is implemented in `scripts/eval_rwtd.py` and `src/texow_sam/post/aggregate_to_binary.py`.

---

## Determinism and robustness

- deterministic seeds (`runtime.seed`, `runtime.deterministic`)
- detailed logs with environment info
- cache support:
  - `data/cache/calibration`
  - `data/cache/openworldsam`
- clear runtime errors if OpenWorldSAM is unavailable/misconfigured

---

## Repository layout

```text
repo/
  README.md
  requirements.txt
  pyproject.toml
  configs/default.yaml
  data/
  outputs/
  src/texow_sam/
    utils/
    datasets/
    prompts/
    models/
    post/
    pipelines/
  scripts/
    calibrate_prompts.py
    run_rwtd.py
    eval_rwtd.py
    run_on_folder.py
    visualize_one.py
```
