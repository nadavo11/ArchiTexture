"""Canonical GT-aided oracle + no-learning baselines on the canonical SAM2 bank (RWTD-256).
Pure mask-vs-GT geometry (no encoder) -> fast. Permutation-invariant mIoU/ARI.
Baselines: largest proposal, most-balanced (area~half). Oracle: best single proposal;
best 2-proposal complementary union (finite-family upper bound over singletons+pairs subset).
"""
import argparse, csv, json
from pathlib import Path
import numpy as np, cv2
from scipy.io import loadmat
from texturesam_v2.metrics import rwtd_invariant_metrics


def load_gt(edge, iid):
    seg = np.asarray(loadmat(Path(edge)/f"{iid}.mat")["groundTruth"][0,0]["Segmentation"][0,0], np.uint8)
    return (seg == seg.flat[0]).astype(np.uint8)


def load_bank(bank, iid, shape, cap=40):
    props=[]
    for f in sorted(Path(bank).glob(f"mask_*_{iid}.png")):
        m=cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if m is None: continue
        if m.shape!=shape: m=cv2.resize(m,(shape[1],shape[0]),interpolation=cv2.INTER_NEAREST)
        props.append((m>127).astype(np.uint8))
    props.sort(key=lambda a:-int(a.sum()))
    return props[:cap]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--images",required=True); ap.add_argument("--edge",required=True)
    ap.add_argument("--bank",required=True); ap.add_argument("--out",required=True); ap.add_argument("--cap",type=int,default=40)
    a=ap.parse_args()
    rows=[]
    imgs=sorted(Path(a.images).glob("*.jpg"))+sorted(Path(a.images).glob("*.png"))
    for p in imgs:
        iid=p.stem
        if not (Path(a.edge)/f"{iid}.mat").exists(): continue
        rgb=cv2.imread(str(p)); shape=rgb.shape[:2]
        gt=load_gt(a.edge,iid)
        if gt.shape!=shape: gt=cv2.resize(gt,(shape[1],shape[0]),interpolation=cv2.INTER_NEAREST)
        props=load_bank(a.bank,iid,shape,a.cap)
        if not props:
            rows.append({"image_id":iid,"n":0,"single_miou":0,"single_ari":0,"largest_miou":0,"largest_ari":0,"balanced_miou":0,"balanced_ari":0,"upper_miou":0,"upper_ari":0}); continue
        half=shape[0]*shape[1]/2
        # per-proposal metrics
        met=[rwtd_invariant_metrics(m,gt) for m in props]
        ious=np.array([x.iou for x in met]); aris=np.array([x.ari for x in met])
        bi=int(ious.argmax())
        areas=np.array([int(m.sum()) for m in props])
        li=int(areas.argmax())
        ci=int(np.abs(areas-half).argmin())
        # upper: best over singletons + best complementary pair-union (cap pairs for speed: top-12 by area)
        top=list(np.argsort(-areas)[:12])
        best_u=met[bi]
        for ii in range(len(top)):
            for jj in range(ii+1,len(top)):
                u=((props[top[ii]]|props[top[jj]])>0).astype(np.uint8)
                m=rwtd_invariant_metrics(u,gt)
                if m.iou>best_u.iou: best_u=m
        rows.append({"image_id":iid,"n":len(props),
            "single_miou":round(met[bi].iou,4),"single_ari":round(met[bi].ari,4),
            "largest_miou":round(met[li].iou,4),"largest_ari":round(met[li].ari,4),
            "balanced_miou":round(met[ci].iou,4),"balanced_ari":round(met[ci].ari,4),
            "upper_miou":round(best_u.iou,4),"upper_ari":round(best_u.ari,4)})
        if len(rows)%50==0: print(f"...{len(rows)}",flush=True)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    with open(a.out,"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    def mn(k): return round(float(np.mean([r[k] for r in rows])),4)
    summ={"n":len(rows)}
    for k in ("single_miou","single_ari","largest_miou","largest_ari","balanced_miou","balanced_ari","upper_miou","upper_ari"): summ[k]=mn(k)
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summ,indent=2))
    print("ORACLE_BASE",json.dumps(summ))


if __name__=="__main__": main()
