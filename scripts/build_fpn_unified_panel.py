#!/usr/bin/env python3
"""Qualitative FPN panel built from unified prediction exports, with unified annotations.

Per-image score = mean over that image's two annotated-region rows, matching
`fpn_unified_per_image.csv`. Cases are chosen by deterministic argmax/argmin on unified
per-image ARI; no hand picking. Annotations are unified ARI/mIoU only -- no legacy
evaluator numbers appear anywhere on the panel.

Usage:  python scripts/build_fpn_unified_panel.py
"""
from __future__ import annotations
import csv, json, subprocess, sys
from pathlib import Path
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT/"artifact/results/official_rwtd_unified"
MASKS = ROOT/"artifact/results/fpn_unified_masks"
GT = ROOT/"ArchiTexture_NeurIPS_ED_submission_20260502/TextureSAM_upstream_20260303/Kaust256"
ARMS = [("B0","fpn_0 -> 64"),("B1","fpn_1 -> 64"),("B2","fpn_2 (64)")]

def load_per_image():
    d = {}
    for r in csv.DictReader(open(PKG/"fpn_unified_per_image.csv")):
        d[int(r["image_id"])] = {k: float(v) for k, v in r.items() if k != "image_id"}
    return d

def overlay(img, mask):
    vis = img.copy()
    col = np.zeros_like(vis); col[mask] = (55,120,235); col[~mask] = (230,56,70)
    return (0.45*vis + 0.55*col).astype(np.uint8)

def main():
    commit = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    pi = load_per_image()
    ids = sorted(pi)
    d = {i: pi[i]["B0::ari"] - pi[i]["B2::ari"] for i in ids}
    # deterministic selection on unified per-image ARI
    cases = [
        ("fpn_2 best", max(ids, key=lambda i: pi[i]["B2::ari"])),
        ("largest fpn_0 advantage", max(ids, key=lambda i: d[i])),
        ("largest fpn_2 advantage", min(ids, key=lambda i: d[i])),
        ("median case", sorted(ids, key=lambda i: pi[i]["B2::ari"])[len(ids)//2]),
    ]
    sel = {"selection_rule": "deterministic argmax/argmin on unified per-image ARI",
           "per_image_aggregation": "mean over the image's two annotated-region rows",
           "annotations": "unified ARI / mIoU only", "commit": commit, "cases": []}

    fig, axes = plt.subplots(len(cases), 5, figsize=(15, 3.1*len(cases)))
    for r,(why,i) in enumerate(cases):
        img = cv2.cvtColor(cv2.imread(str(GT/"images"/f"{i}.jpg")) if (GT/"images"/f"{i}.jpg").exists()
                           else cv2.imread(str(GT/"images"/f"{i}.png")), cv2.COLOR_BGR2RGB)
        g = cv2.imread(str(GT/"labeles"/f"{i}.png"), cv2.IMREAD_GRAYSCALE) == 0
        axes[r,0].imshow(img); axes[r,0].set_title(f"image {i}\n{why}", fontsize=9)
        axes[r,1].imshow(overlay(img, g)); axes[r,1].set_title("ground truth", fontsize=9)
        for c,(arm,label) in enumerate(ARMS):
            m = cv2.imread(str(MASKS/arm/f"mask_0_{i}.png"), cv2.IMREAD_GRAYSCALE) == 255
            axes[r,2+c].imshow(overlay(img, m))
            axes[r,2+c].set_title(f"{label}\nARI {pi[i][f'{arm}::ari']:.3f} / mIoU {pi[i][f'{arm}::miou']:.3f}",
                                  fontsize=9)
        for a in axes[r]: a.axis("off")
        sel["cases"].append({"image_id": i, "reason": why,
                             **{f"{a}_{m}": pi[i][f"{a}::{m}"] for a,_ in ARMS for m in ("ari","miou")}})
    fig.suptitle("Frozen SAM pyramid levels on RWTD — unified evaluation "
                 "(253 images, 506 annotated regions)", fontsize=11)
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(PKG/f"fpn_unified_qualitative_panel.{ext}", bbox_inches="tight", dpi=180)
    plt.close(fig)

    # explicit image-319 counterexample verdict
    c = {arm: {m: pi[319][f"{arm}::{m}"] for m in ("ari","miou")} for arm,_ in ARMS+[("A0","fpn_0 native")]}
    verdict = {
        "image_id": 319,
        "unified_per_image": c,
        "fpn0_matched_beats_fpn2_ari": bool(c["B0"]["ari"] > c["B2"]["ari"]),
        "fpn0_matched_beats_fpn2_miou": bool(c["B0"]["miou"] > c["B2"]["miou"]),
        "fpn0_native_beats_fpn2_ari": bool(c["A0"]["ari"] > c["B2"]["ari"]),
        "rank_of_319_by_fpn0_matched_advantage": int(sorted(ids, key=lambda i: -d[i]).index(319)) + 1,
    }
    sel["image_319_counterexample"] = verdict
    (PKG/"fpn_unified_qualitative_manifest.json").write_text(json.dumps(sel, indent=2)+"\n")
    print(json.dumps(verdict, indent=2))
    print("selected:", [(w,i) for w,i in cases])

if __name__ == "__main__":
    main()
