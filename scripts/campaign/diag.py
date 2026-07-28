import sys, time
t=time.time()
def log(m): print(f"[{round(time.time()-t,1)}s] {m}", flush=True)
log("start")
import numpy as np, cv2, torch, pickle
from pathlib import Path
log(f"torch cuda={torch.cuda.is_available()}")
from texturesam_v2.ptd_encoder import PTDEncoderConfig, PTDTextureEncoder
ENC=Path.home()/"architexture_repro/artifacts/ptd_encoder_swinb_pre_ring.pt"
log("building encoder...")
enc=PTDTextureEncoder(PTDEncoderConfig(checkpoint=ENC, device="cuda", use_ring_context=True, ring_dilation=9, ring_min_pixels=24))
dev=next(enc.model.parameters()).device
log(f"encoder built device={dev}")
# one real image + a few proposals
img=Path.home()/"DiffusionEdge/RWTD/image/val/101.jpg"
rgb=cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2RGB)
bank=Path.home()/"architexture_repro/banks/rwtd_canonical_v1"
props=[]
for f in sorted(bank.glob("mask_*_101.png"))[:40]:
    m=cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    if m is not None: props.append((m>127).astype(np.uint8))
log(f"loaded {len(props)} props, img {rgb.shape}")
log("encode_regions...")
t1=time.time(); d=enc.encode_regions(rgb, props[:10]); log(f"encoded 10 regions in {round(time.time()-t1,2)}s dim={np.asarray(d[0]).shape}")
# bundle scorer
from texturesam_v2.consolidator import TextureSAMV2Consolidator, ConsolidationConfig
from texturesam_v2.merge import MergeConfig
b=Path.home()/"architexture_repro/bundles/v3_seed1337.pkl"
payload=pickle.load(open(b,"rb")); log(f"bundle feature_version={payload.get('feature_version')}")
cfg=ConsolidationConfig(min_area=32, descriptor_mode="hybrid_ptd", ptd_checkpoint=ENC, ptd_device="cuda",
    learned_bundle=b, merge=MergeConfig(adjacency_dilation=3, merge_threshold=0.5, w_texture=0.65, w_boundary=0.30, w_hetero=0.20),
    objective_lambda=0.45, objective_mu=0.30)
log("building consolidator...")
cons=TextureSAMV2Consolidator(cfg); log("consolidator built")
log("running consolidate on 1 image...")
t2=time.time(); mask,_=cons(rgb, props); log(f"consolidate done in {round(time.time()-t2,2)}s mask_sum={int(mask.sum())}")
log("DONE")
