#!/usr/bin/env bash
# Run DeTexture ADE20K eval with frozen SAM-2 coarse-only feature clustering.
# Expected to be executed on an H100 server.
# Usage: bash run_detexture_sam2_h100.sh [REPO_ROOT]
set -euo pipefail

REPO_ROOT="${1:-$HOME/ArchiTexture}"
DATASET_ROOT="$REPO_ROOT/datasets/ADE20k_Detexture"
HF_REPO="anon-detexture-neurips-2026/ADE20k_Detecture"
VARIANT="feature_cluster_coarse_to_fine_global_pooled_init_coarse_only_sam2"
OUT_DIR="$REPO_ROOT/outputs/detexture_sam2_h100"
PYTHON="$REPO_ROOT/.venv/bin/python"
MAIN="$REPO_ROOT/scripts/feature_clustering/main.py"

echo "=== Step 1: download dataset ==="
if [ -d "$DATASET_ROOT/assets/crops" ] && [ -d "$DATASET_ROOT/assets/masks" ]; then
  echo "Dataset already present at $DATASET_ROOT — skipping download."
else
  huggingface-cli download "$HF_REPO" \
    --repo-type dataset \
    --local-dir "$DATASET_ROOT"
  echo "Download complete."
fi

echo "=== Step 2: install SAM-2 if missing ==="
if ! "$PYTHON" -c "import sam2" 2>/dev/null; then
  "$PYTHON" -m pip install "SAM-2 @ git+https://github.com/facebookresearch/sam2.git" --quiet
fi

echo "=== Step 3: run eval ==="
mkdir -p "$OUT_DIR"
"$PYTHON" "$MAIN" eval-detexture-binary \
  --dataset-root "$DATASET_ROOT" \
  --variant "$VARIANT" \
  --device cuda \
  --failure-policy skip \
  --save-visuals \
  --save-pooled-feature-pca-overlay \
  --output-dir "$OUT_DIR"

echo "=== Done ==="
echo "Results: $OUT_DIR/summary.json"
echo "Visuals: $OUT_DIR/visuals/"
