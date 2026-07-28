import argparse, json, time
from pathlib import Path
from texturesam_v2.ptd_v4_set import PTDV4SetTrainConfig, train_ptd_v4_set_models

PTD = Path.home()/"architexture_repro/datasets/ptd/extracted"
ENC = Path.home()/"architexture_repro/artifacts/ptd_encoder_swinb_pre_ring.pt"

ap=argparse.ArgumentParser()
ap.add_argument("--seed",type=int,required=True); ap.add_argument("--num-samples",type=int,default=1400)
ap.add_argument("--v3-bundle",default="")
ap.add_argument("--out-bundle",default="")
a=ap.parse_args()
v3=Path(a.v3_bundle) if a.v3_bundle else Path.home()/f"architexture_repro/bundles/v3_seed{a.seed}.pkl"
out=Path(a.out_bundle) if a.out_bundle else Path.home()/f"architexture_repro/bundles/v4_seed{a.seed}.pkl"
cfg=PTDV4SetTrainConfig(ptd_root=PTD, ptd_encoder_ckpt=ENC, ptd_v3_bundle=v3,
    out_bundle=out, out_metrics_json=out.with_suffix(".metrics.json"),
    num_samples=a.num_samples, random_seed=a.seed)
t=time.time(); m=train_ptd_v4_set_models(cfg)
print("V4_OK", json.dumps({"seed":a.seed,"seconds":round(time.time()-t,1),"bundle":str(out),"metrics":m}))
