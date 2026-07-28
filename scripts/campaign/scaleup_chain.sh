#!/usr/bin/env bash
set -x
cd $HOME/architexture_repro/code
PY=$HOME/architexture_repro/.venv/bin/python
export PYTHONPATH=$HOME/architexture_repro/code
B=$HOME/architexture_repro/bundles
R=$HOME/architexture_repro/results
# wait for scaled v3 bundle
while [ ! -f $B/v3_s3500_seed1337.pkl ]; do sleep 20; done
sleep 5
# train v4 @3500 on the scaled v3
$PY -u train_v4.py --seed 1337 --num-samples 3500 --v3-bundle $B/v3_s3500_seed1337.pkl --out-bundle $B/v4_s3500_seed1337.pkl
# eval with scaled v4 bundle
$PY -u canonical_infer_eval.py --images $HOME/DiffusionEdge/RWTD/image/val --edge $HOME/DiffusionEdge/RWTD/edge/val --bank $HOME/architexture_repro/banks/rwtd_canonical_v1 --bundle $B/v4_s3500_seed1337.pkl --encoder $HOME/architexture_repro/artifacts/ptd_encoder_swinb_pre_ring.pt --max-prop 40 --out $R/canonical_v4s3500_seed1337.csv | grep CANON_EVAL
echo SCALEUP_CHAIN_DONE
