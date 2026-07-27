"""V4 Priority 4 — RWTD operational failure audit (measurable, precedence-ordered).

Joins the retained oracle per-image CSV (bank-availability signals: upper / single /
topk / core / final IoU+ARI on RWTD full-256) with the deployed acute-rescue per-image
CSV (decision flags: ambiguous_flag, decision_margin). Every image is assigned exactly
one category by a fixed precedence. Thresholds are declared up front and logged.

Categories cover exactly the six requested operational conditions plus SUCCESS and an
explicit RESIDUAL bucket (so nothing is silently forced into a clean taxonomy).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rebuttal/v4_operational_audit"
OUT.mkdir(parents=True, exist_ok=True)

ORACLE = (ROOT / "outputs/rebuttal/proposal_bank_recoverability/"
          "oracles_rwtd_full256/rwtd_proposal_oracles_per_image.csv")
DEPLOY = (ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/reports/"
          "release_swinb_full256_audit/texturesam2_acute_learned_rescue/per_image.csv")

# --- declared thresholds (precedence rules fixed BEFORE counting) ---
T_GOOD = 0.50        # final_iou at/above which a partition is "adequate"
T_ARI_COHERENT = 0.30  # final_ari at/above which the partition is coherent (right side)
T_ARI_WRONGSIDE = 0.10  # final_ari below which the partition is incoherent / opposite
T_BANK_FLOOR = 0.50  # upper_iou below which even the best bank combo is inadequate
T_MISS_MARGIN = 0.15  # how much better an available candidate must be than final to count as "missed"
T_UNDER_LOW = 0.30   # lower bound of the "right region but under-covered" band
T_LOWMARGIN = 0.05   # decision_margin below which the choice is borderline

PRECEDENCE = [
    "SUCCESS",
    "NO_SUITABLE_PROPOSAL",
    "SINGLE_AVAILABLE_NOT_SELECTED",
    "FRAGMENTS_MISGROUPED",
    "WRONG_COMPLEMENTARY_SIDE",
    "CORRECT_REGION_UNDERCOVERED",
    "LOW_MARGIN_AMBIGUITY",
    "RESIDUAL_UNCLASSIFIED",
]


def classify(r: dict) -> str:
    final_iou, final_ari = r["final_iou"], r["final_ari"]
    upper_iou = r["upper_iou"]; single_iou = r["single_iou"]; topk_iou = r["topk_iou"]
    ambiguous = r.get("ambiguous_flag", 0); margin = r.get("decision_margin", 1.0)

    if final_iou >= T_GOOD and final_ari >= T_ARI_COHERENT:
        return "SUCCESS"
    if upper_iou < T_BANK_FLOOR:
        return "NO_SUITABLE_PROPOSAL"
    if single_iou >= T_GOOD and (single_iou - final_iou) >= T_MISS_MARGIN:
        return "SINGLE_AVAILABLE_NOT_SELECTED"
    if topk_iou >= T_GOOD and (topk_iou - final_iou) >= T_MISS_MARGIN:
        return "FRAGMENTS_MISGROUPED"
    if final_ari < T_ARI_WRONGSIDE:
        return "WRONG_COMPLEMENTARY_SIDE"
    if T_UNDER_LOW <= final_iou < T_GOOD and final_ari >= T_ARI_WRONGSIDE:
        return "CORRECT_REGION_UNDERCOVERED"
    if ambiguous == 1 or margin < T_LOWMARGIN:
        return "LOW_MARGIN_AMBIGUITY"
    return "RESIDUAL_UNCLASSIFIED"


def main() -> int:
    oracle = {r["image_id"]: r for r in csv.DictReader(ORACLE.open())}
    deploy = {r["image_id"]: r for r in csv.DictReader(DEPLOY.open())}

    def f(r, k, default=None):
        v = r.get(k, "")
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    rows = []
    for iid, orow in oracle.items():
        drow = deploy.get(iid, {})
        rec = {
            "image_id": iid,
            "final_iou": f(orow, "final_iou", 0.0), "final_ari": f(orow, "final_ari", 0.0),
            "core_iou": f(orow, "core_iou", 0.0),
            "single_iou": f(orow, "single_iou", 0.0), "topk_iou": f(orow, "topk_iou", 0.0),
            "upper_iou": f(orow, "upper_iou", 0.0),
            "proposal_count": f(orow, "proposal_count", 0),
            "ambiguous_flag": int(f(drow, "ambiguous_flag", 0) or 0),
            "decision_margin": f(drow, "decision_margin", 1.0),
        }
        rec["category"] = classify(rec)
        rows.append(rec)

    counts = {c: 0 for c in PRECEDENCE}
    for r in rows:
        counts[r["category"]] += 1
    n = len(rows)
    props = {c: counts[c] / n for c in PRECEDENCE}

    with (OUT / "per_image_categories.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # 12 representative cases: up to 2 per non-empty category, prefer clearest examples
    cases = []
    for c in PRECEDENCE:
        members = [r for r in rows if r["category"] == c]
        members.sort(key=lambda r: r["final_iou"])  # clearest failures first (low final)
        for r in members[:2]:
            cases.append({"category": c, **{k: r[k] for k in
                          ("image_id", "final_iou", "final_ari", "core_iou",
                           "single_iou", "topk_iou", "upper_iou", "decision_margin")}})
        if len(cases) >= 12 and c not in ("SUCCESS",):
            pass
    cases = cases[:12]
    with (OUT / "representative_cases.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cases[0]))
        w.writeheader(); w.writerows(cases)

    summary = {
        "n_images": n,
        "evaluator": "official no-agg (retained oracle per-image) + deployed acute per-image flags",
        "thresholds": {"T_GOOD": T_GOOD, "T_ARI_COHERENT": T_ARI_COHERENT,
                       "T_ARI_WRONGSIDE": T_ARI_WRONGSIDE, "T_BANK_FLOOR": T_BANK_FLOOR,
                       "T_MISS_MARGIN": T_MISS_MARGIN, "T_UNDER_LOW": T_UNDER_LOW,
                       "T_LOWMARGIN": T_LOWMARGIN},
        "precedence": PRECEDENCE,
        "counts": counts, "proportions": props,
        "reliability_note": ("Bank-availability categories (NO_SUITABLE_PROPOSAL, "
                             "SINGLE_AVAILABLE_NOT_SELECTED, FRAGMENTS_MISGROUPED) rely on the "
                             "retained oracle per-image CSV, NOT on the original proposal bank "
                             "(empty on disk). They are therefore reproducible from retained "
                             "outputs but not re-derivable from the bank itself."),
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"n={n}")
    for c in PRECEDENCE:
        print(f"  {c:34s} {counts[c]:4d}  {props[c]*100:5.1f}%")
    print("WROTE", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
