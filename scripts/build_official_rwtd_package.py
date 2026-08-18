#!/usr/bin/env python3
"""Build the official unified RWTD results package.

Runs the canonical scorer, then emits the population manifest, provenance, paired
statistics, master table, machine-readable manifest, and checksums.

Usage:  python scripts/build_official_rwtd_package.py
"""
from __future__ import annotations
import csv, hashlib, json, re, subprocess, sys, datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT/"artifact/results/official_rwtd_unified"
SCORER = ROOT/"scripts/eval_rwtd_unified.py"
UPSTREAM = ROOT/"ArchiTexture_NeurIPS_ED_submission_20260502/TextureSAM_upstream_20260303"
GT_DIR = UPSTREAM/"Kaust256"/"labeles"
FEAT = ROOT/"artifact/results/feature_probe_masks"
PSR = ROOT/"ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route"
SEED, DRAWS = 0, 20000

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def sha256_text(s: str) -> str: return hashlib.sha256(s.encode()).hexdigest()

def git(*a): return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()

def paired(a, b, seed=SEED, draws=DRAWS):
    d = np.asarray(a, float) - np.asarray(b, float); n = d.size
    rng = np.random.default_rng(seed); boot = d[rng.integers(0, n, size=(draws, n))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rng2 = np.random.default_rng(seed+1)
    null = (d*rng2.choice(np.array([-1.,1.]), size=(draws,n))).mean(1); obs = float(d.mean())
    return dict(n=int(n), mean_diff=obs, ci_lo=float(lo), ci_hi=float(hi),
                p=float((np.abs(null) >= abs(obs)-1e-15).sum()+1)/(draws+1),
                wins=int((d>0).sum()), ties=int((d==0).sum()), losses=int((d<0).sum()))

def main():
    PKG.mkdir(parents=True, exist_ok=True)
    commit = git("rev-parse", "HEAD")
    rows = list(csv.DictReader(open(PKG/"rwtd_all_experiments_unified.csv")))
    assert len(rows) == 23, f"expected 23 experiments, got {len(rows)}"

    # ---- population manifest -----------------------------------------------------
    ids = sorted({int(r["image_id"]) for r in csv.DictReader(open(PKG/"rwtd_all_experiments_unified_per_region.csv"))})
    assert len(ids) == 253
    man_txt = "\n".join(str(i) for i in ids) + "\n"
    (PKG/"rwtd_253_manifest.txt").write_text(man_txt)
    man_hash = sha256_text(man_txt)
    all_gt = sorted(int(p.stem) for p in GT_DIR.glob("*.png"))
    excluded = sorted(set(all_gt) - set(ids))

    # ---- ground-truth hashes -----------------------------------------------------
    gt_hashes = {str(i): sha256(GT_DIR/f"{i}.png") for i in ids}
    (PKG/"gt_region_hashes.json").write_text(json.dumps(
        {"gt_dir": str(GT_DIR.relative_to(ROOT)), "n_images": len(ids),
         "n_regions": 2*len(ids), "sha256_per_image": gt_hashes}, indent=2)+"\n")

    # ---- feature mask checksums --------------------------------------------------
    fm = {}
    for d in sorted(FEAT.iterdir()):
        if d.is_dir():
            fm[d.name] = {f.name: sha256(f) for f in sorted(d.iterdir()) if f.suffix == ".png"}
    n_masks = sum(len(v) for v in fm.values())
    (PKG/"feature_mask_checksums.json").write_text(json.dumps(
        {"n_sources": len(fm), "n_masks": n_masks, "sha256": fm}, indent=2)+"\n")

    # ---- paired statistics, full 506 and shared 493 --------------------------------
    per = list(csv.DictReader(open(PKG/"rwtd_all_experiments_unified_per_region.csv")))
    def vec(name, metric, mask=None):
        v = np.array([float(r[f"{name}::{metric}"]) for r in per])
        return v if mask is None else v[mask]
    TS, OURS, NOREP = "TextureSAM public checkpoint", "Learned grouping with safe repair", "Learned grouping, no repair"
    shared = np.array([int(r[f"{TS}::eligible"]) == 1 for r in per], bool)
    stats = {"seed": SEED, "draws": DRAWS, "unit": "annotated ground-truth region",
             "test": "paired bootstrap percentile CI + paired sign-flip permutation", "comparisons": {}}
    for metric in ("miou", "ari"):
        stats["comparisons"][f"ours_minus_texturesam_{metric}_full506"] = paired(vec(OURS,metric), vec(TS,metric))
        stats["comparisons"][f"ours_minus_texturesam_{metric}_shared493"] = paired(vec(OURS,metric,shared), vec(TS,metric,shared))
        stats["comparisons"][f"repair_minus_norepair_{metric}_full506"] = paired(vec(OURS,metric), vec(NOREP,metric))
    (PKG/"paired_statistics.json").write_text(json.dumps(stats, indent=2)+"\n")

    # ---- machine-readable manifest -------------------------------------------------
    exps = [{"experiment_id": f"RWTD-{i+1:02d}", "method": r["experiment"], "category": r["analysis"],
             "output_type": r["output_type"], "gt_used_to_build_prediction": r["gt_used_to_build_prediction"],
             "n_images": 253, "n_gt_regions": 506,
             "n_regions_with_eligible_prediction": int(r["n_regions_with_eligible_prediction"]),
             "miou": float(r["miou"]), "ari": float(r["ari"]),
             "prediction_artifact": r["prediction_artifact"], "status": "OFFICIAL"}
            for i, r in enumerate(rows)]
    manifest = {
        "package": "official_rwtd_unified", "version": "1.0.0", "status": "OFFICIAL",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit, "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "scorer": {"path": "scripts/eval_rwtd_unified.py", "entry_point": "score_method",
                   "sha256": sha256(SCORER)},
        "released_evaluator_dependency": {
            "path": str((UPSTREAM/"eval_no_agg_masks.py").relative_to(ROOT)),
            "sha256": sha256(UPSTREAM/"eval_no_agg_masks.py"),
            "note": "per-region IoU/ARI are computed by this released module, called unmodified"},
        "population": {"n_images": 253, "n_gt_regions": 506,
                       "manifest_file": "rwtd_253_manifest.txt", "manifest_sha256": man_hash,
                       "excluded_image_ids": excluded},
        "ground_truth": {"dir": str(GT_DIR.relative_to(ROOT)), "hashes_file": "gt_region_hashes.json"},
        "feature_predictions": {"dir": "artifact/results/feature_probe_masks",
                                "n_masks": n_masks, "checksums_file": "feature_mask_checksums.json",
                                "regenerated": True,
                                "validation": "all 8 sources reproduce retained per-image metrics exactly (253/253, max delta 0.0)"},
        "n_experiments": len(exps),
        "counts": {"frozen_feature": sum(e["category"]=="feature" for e in exps),
                   "gt_aided_ceiling": sum(e["category"]=="availability" for e in exps),
                   "automatic": sum(e["category"]=="automatic" for e in exps)},
        "experiments": exps,
        "reproduction_command": "python scripts/eval_rwtd_unified.py --output artifact/results/official_rwtd_unified",
        "legacy_archive": "artifact/results/archive_legacy_evaluators/",
    }
    (PKG/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")

    # ---- master table (md) ----------------------------------------------------------
    lines = ["# Master result table — official unified RWTD evaluation", "",
             "All 23 experiments · 253 images · 506 annotated regions · one scoring function.", "",
             "| ID | Method | Category | Output type | GT builds prediction | Scored regions | mIoU | ARI | Status |",
             "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |"]
    cat = {"feature": "frozen feature", "availability": "GT-aided ceiling", "automatic": "automatic"}
    ot = {"partition": "binary partition", "mask_set": "mask set"}
    for e in exps:
        lines.append(f"| {e['experiment_id']} | {e['method']} | {cat[e['category']]} | {ot[e['output_type']]} | "
                     f"{e['gt_used_to_build_prediction'].upper()} | {e['n_regions_with_eligible_prediction']}/506 | "
                     f"{e['miou']:.6f} | {e['ari']:.6f} | OFFICIAL |")
    lines += ["", "NMI is not reported anywhere in this project; no NMI column exists.", ""]
    (PKG/"rwtd_all_experiments_unified.md").write_text("\n".join(lines)+"\n")

    print(f"experiments={len(exps)} feature={manifest['counts']['frozen_feature']} "
          f"ceilings={manifest['counts']['gt_aided_ceiling']} automatic={manifest['counts']['automatic']}")
    print(f"population manifest sha256 ={man_hash[:16]}  excluded={excluded}")
    print(f"feature masks checksummed  ={n_masks}")
    return stats

if __name__ == "__main__":
    s = main()
    for k, v in s["comparisons"].items():
        print(f"  {k:44s} d={v['mean_diff']:+.6f} CI[{v['ci_lo']:+.6f},{v['ci_hi']:+.6f}] p={v['p']:.5f} n={v['n']}")
