#!/usr/bin/env python3
"""Assemble the shared-generator control package: manifests, bank stats, hashes."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "artifact/results/shared_generator_rwtd_stld_control"
WORK = Path("/home/nada/shared_gen_control")

SRC = {
    "rwtd": (ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502/TextureSAM_upstream_20260303/Kaust256/images",
             ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502/TextureSAM_upstream_20260303/Kaust256/labeles",
             ".jpg"),
    "stld": (ROOT / "datasets/STLD/images", ROOT / "datasets/STLD/labels", ".png"),
}

PRED_DIRS = {
    "raw": "runs/{ds}/official_masks",
    "stagea_core": "readout/{ds}/stagea/strict_ptd_learned/official_masks",
    "stagea_repair": "readout/{ds}/acute/texturesam2_acute_learned_rescue/official_masks",
    "oracle_single": "oracles/{ds}/single_proposal_oracle/official_export",
    "oracle_grouped": "oracles/{ds}/compatible_component_oracle/official_export",
    "oracle_topk": "oracles/{ds}/topk_union_oracle/official_export",
    "oracle_repair": "oracles/{ds}/rescue_candidate_oracle/official_export",
    "oracle_family": "oracles/{ds}/bank_upper_bound_oracle/official_export",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    PKG.mkdir(parents=True, exist_ok=True)

    # population manifests
    for ds, (img_d, lab_d, ext) in SRC.items():
        ids = sorted((p.stem for p in img_d.glob(f"*{ext}")), key=int)
        rows = [{
            "image_id": i,
            "image_sha256": sha256(img_d / f"{i}{ext}"),
            "label_sha256": sha256(lab_d / f"{i}.png"),
        } for i in ids]
        out = PKG / f"{ds}_population_manifest.csv"
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        digest = hashlib.sha256(
            "".join(f"{r['image_id']}:{r['image_sha256']}:{r['label_sha256']}\n" for r in rows).encode()
        ).hexdigest()
        print(f"{ds}: {len(rows)} images  population_digest={digest}")

    # bank statistics
    stats = {}
    for ds in SRC:
        p = WORK / f"banks/{ds}_build_result.json"
        if p.exists():
            stats[ds] = ast.literal_eval(p.read_text().strip())
    (PKG / "proposal_bank_statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    for ds, s in stats.items():
        print(f"{ds} bank: written={s['total_written']} images={s['num_images']} "
              f"mean={s['masks_per_image_mean']:.3f} median={s['masks_per_image_median']} "
              f"min={s['masks_per_image_min']} max={s['masks_per_image_max']} "
              f"dup_skipped={s['skipped_dup']} cap_pruned={s['pruned_by_cap']}")

    # prediction hashes
    preds = {}
    for ds in SRC:
        preds[ds] = {}
        for row, tmpl in PRED_DIRS.items():
            d = WORK / tmpl.format(ds=ds)
            if not d.exists():
                continue
            preds[ds][row] = {p.name: sha256(p) for p in sorted(d.glob("mask_*_*.png"))}
    (PKG / "prediction_hashes.json").write_text(json.dumps(preds, indent=2) + "\n")
    for ds in preds:
        print(f"{ds} prediction sets hashed: "
              + ", ".join(f"{k}={len(v)}" for k, v in preds[ds].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
