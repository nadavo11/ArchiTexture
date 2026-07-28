"""Aggregate canonical Path B results into Table 2/3 with 3-seed mean+/-std and paired bootstrap.
Run locally after pulling the H100 result CSVs into a dir.
  python canonical_aggregate.py --results-dir <dir> --out-dir results/canonical_v1
"""
import argparse, csv, json
from pathlib import Path
import numpy as np

N_BOOT=10000; SEED=0

def read(p):
    return {r["image_id"]: r for r in csv.DictReader(open(p))}

def paired(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); d=a-b; n=len(d)
    rng=np.random.default_rng(SEED); idx=rng.integers(0,n,size=(N_BOOT,n)); boot=d[idx].mean(1)
    sd=d.std(ddof=1)
    return {"mean_a":float(a.mean()),"mean_b":float(b.mean()),"diff":float(d.mean()),
            "ci_low":float(np.quantile(boot,.025)),"ci_high":float(np.quantile(boot,.975)),
            "sig":bool(np.quantile(boot,.025)>0 or np.quantile(boot,.975)<0),
            "dz":float(d.mean()/sd) if sd>0 else 0.0}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--results-dir",required=True); ap.add_argument("--out-dir",required=True)
    a=ap.parse_args(); rd=Path(a.results_dir); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    seeds=[1337,1338,1339]
    seed_data={s:read(rd/f"canonical_rwtd_seed{s}.csv") for s in seeds}
    ids=sorted(seed_data[1337], key=lambda x:(len(x),x))
    # per-method across-seed: mean per seed then mean+std over seeds
    def method_stats(col):
        per_seed=[np.mean([float(seed_data[s][i][col]) for i in ids]) for s in seeds]
        return round(float(np.mean(per_seed)),4), round(float(np.std(per_seed)),4), per_seed
    table3={}
    for name,col in (("learned_grouping","group_miou"),("learned_grouping_ari","group_ari"),
                     ("learned_selector","sel_miou"),("learned_selector_ari","sel_ari")):
        m,sd,ps=method_stats(col); table3[name]={"mean":m,"seed_std":sd,"per_seed":[round(x,4) for x in ps]}
    # oracle + baselines
    ob=read(rd/"canonical_oracle_baselines.csv")
    def obm(col): return round(float(np.mean([float(ob[i][col]) for i in ob])),4)
    table2={k:obm(k) for k in ("single_miou","single_ari","largest_miou","largest_ari",
                               "balanced_miou","balanced_ari","upper_miou","upper_ari")}
    # paired: grouping(seed1337) vs baselines (on shared ids)
    g=[float(seed_data[1337][i]["group_miou"]) for i in ids]
    cmp={}
    for name,col in (("vs_largest","largest_miou"),("vs_balanced","balanced_miou"),("vs_single_oracle","single_miou"),("vs_upper","upper_miou")):
        b=[float(ob[i][col]) for i in ids if i in ob]
        gg=[float(seed_data[1337][i]["group_miou"]) for i in ids if i in ob]
        cmp[name]=paired(gg,b) if col!="single_miou" and col!="upper_miou" else paired(b,gg)  # oracle-minus-grouping
    result={"scale":"permutation-invariant per-image mIoU/ARI","n_images":len(ids),"seeds":seeds,
            "table3_methods":table3,"table2_oracle_baselines":table2,"paired_grouping_seed1337":cmp}
    (out/"canonical_tables.json").write_text(json.dumps(result,indent=2))
    # markdown
    L=["# Canonical Path B RWTD results (reproducible rerun)","",
       f"Permutation-invariant per-image scale, {len(ids)} images, 3 seeds {seeds}.","",
       "## Table 3 — canonical automatic methods (mean +/- seed-std)","",
       "| method | mIoU | ARI |","|---|---|---|",
       f"| learned grouping | {table3['learned_grouping']['mean']} +/- {table3['learned_grouping']['seed_std']} | {table3['learned_grouping_ari']['mean']} +/- {table3['learned_grouping_ari']['seed_std']} |",
       f"| learned single-selector | {table3['learned_selector']['mean']} +/- {table3['learned_selector']['seed_std']} | {table3['learned_selector_ari']['mean']} +/- {table3['learned_selector_ari']['seed_std']} |",
       "","## Table 2 — no-learning baselines + GT-aided oracles (canonical bank)","",
       "| candidate | mIoU | ARI |","|---|---|---|",
       f"| largest proposal | {table2['largest_miou']} | {table2['largest_ari']} |",
       f"| most-balanced proposal | {table2['balanced_miou']} | {table2['balanced_ari']} |",
       f"| best single (oracle) | {table2['single_miou']} | {table2['single_ari']} |",
       f"| best finite-family (oracle upper) | {table2['upper_miou']} | {table2['upper_ari']} |",
       "","## Paired (grouping seed1337 vs, mIoU)",""]
    for k,v in cmp.items():
        L.append(f"- {k}: diff {v['diff']:+.4f} [{v['ci_low']:+.4f},{v['ci_high']:+.4f}] sig={v['sig']} dz={v['dz']:.2f}")
    (out/"CANONICAL_TABLES.md").write_text("\n".join(L)+"\n")
    print("WROTE",out/"CANONICAL_TABLES.md"); print(json.dumps(result["table3_methods"],indent=1))

if __name__=="__main__": main()
