"""V4 Priority 6 — one-command artifact validation.

Validates the retained V4 evidence chain end-to-end from a clean process:
  1. hash the key artifacts (recorded in the report);
  2. re-derive Table 1 (frozen-feature controls, fixed-253) aggregates from per-sample CSVs;
  3. re-derive Table 2/3 (proposal route) aggregates from the retained oracle per-image CSV;
  4. regenerate the paired-statistics and operational-audit outputs;
  5. write a machine + human reproducibility report.

SCOPE: this validates the RETAINED OUTPUTS (feature CSVs, oracle per-image CSV, deployed
per-image CSV) and the derived statistics/audit. It does NOT regenerate the proposal bank or
the learned bundles — both are off-disk in this snapshot (see MISSING_INFORMATION_QUESTIONS).
Run:  python scripts/v4_validate.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rebuttal/v4_validation"
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_TABLE1 = {  # fixed-253 feature controls (mean mIoU, mean ARI)
    "sam2.1-small": (0.8901, 0.8100), "dinov3": (0.8660, 0.7632),
    "sam2.1-large": (0.8353, 0.7255), "mask2former": (0.8223, 0.7109),
    "dinov2": (0.7487, 0.5525), "clip": (0.7068, 0.4836),
    "rgb-lab-gabor": (0.6547, 0.4037), "random": (0.3300, 0.0003),
}
TOL = 5e-3


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_feature_means() -> dict:
    base = ROOT / "outputs/rebuttal"
    means: dict[str, tuple[float, float]] = {}
    # multi-source CSV
    from collections import defaultdict
    acc = defaultdict(list)
    with (base / "feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv").open() as fh:
        for r in csv.DictReader(fh):
            acc[r["source"]].append((float(r["miou"]), float(r["ari"])))
    for extra, d in (("dinov3", "feature_probe_controls_rwtd_fixed253_dinov3"),
                     ("sam2.1-large", "feature_probe_controls_rwtd_fixed253_addamodel"),
                     ("mask2former", "feature_probe_controls_rwtd_fixed253_mask2former")):
        with (base / d / "per_sample_metrics.csv").open() as fh:
            for r in csv.DictReader(fh):
                acc[extra].append((float(r["miou"]), float(r["ari"])))
    for k, v in acc.items():
        arr = np.array(v)
        means[k] = (float(arr[:, 0].mean()), float(arr[:, 1].mean()))
    return means


def proposal_table() -> dict:
    p = (ROOT / "outputs/rebuttal/proposal_bank_recoverability/"
         "oracles_rwtd_full256/rwtd_proposal_oracles_per_image.csv")
    rows = list(csv.DictReader(p.open()))
    def m(c): return float(np.mean([float(r[c]) for r in rows]))
    return {"n": len(rows),
            "core": (m("core_iou"), m("core_ari")),
            "final": (m("final_iou"), m("final_ari")),
            "single_oracle": (m("single_iou"), m("single_ari")),
            "bank_upper": (m("upper_iou"), m("upper_ari"))}


def main() -> int:
    checks = []

    # 1. hashes
    artifacts = [
        "outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
        "outputs/rebuttal/feature_probe_controls_rwtd_fixed253_dinov3/per_sample_metrics.csv",
        "outputs/rebuttal/feature_probe_controls_rwtd_fixed253_addamodel/per_sample_metrics.csv",
        "outputs/rebuttal/feature_probe_controls_rwtd_fixed253_mask2former/per_sample_metrics.csv",
        "outputs/rebuttal/proposal_bank_recoverability/oracles_rwtd_full256/rwtd_proposal_oracles_per_image.csv",
        "outputs/rebuttal/default_sam_fixed253/eval.json",
    ]
    hashes = {}
    for a in artifacts:
        p = ROOT / a
        if p.exists():
            hashes[a] = sha256(p); checks.append(("artifact_present", a, "VERIFIED"))
        else:
            checks.append(("artifact_present", a, "FAILED"))

    # 2. Table 1
    means = load_feature_means()
    t1 = {}
    for src, (em, ea) in EXPECTED_TABLE1.items():
        gm, ga = means.get(src, (None, None))
        ok = gm is not None and abs(gm - em) <= TOL and abs(ga - ea) <= TOL
        t1[src] = {"got": [gm, ga], "expected": [em, ea], "status": "VERIFIED" if ok else "FAILED"}
        checks.append(("table1", src, t1[src]["status"]))

    # 3. Table 2/3
    t23 = proposal_table()

    # 4. regenerate stats + audit
    reruns = {}
    for name, script in (("paired_stats", "scripts/v4_paired_stats.py"),
                         ("operational_audit", "scripts/v4_operational_audit.py")):
        r = subprocess.run([sys.executable, str(ROOT / script)], capture_output=True, text=True)
        reruns[name] = "VERIFIED" if r.returncode == 0 else "FAILED"
        checks.append(("rerun", name, reruns[name]))

    n_fail = sum(1 for _, _, s in checks if s == "FAILED")
    report = {
        "overall": "VERIFIED" if n_fail == 0 else "FAILED",
        "n_checks": len(checks), "n_failed": n_fail,
        "scope": "retained outputs + derived stats/audit; proposal bank & learned bundles are off-disk (not regenerated)",
        "table1_fixed253": t1,
        "table23_proposal": t23,
        "reruns": reruns,
        "artifact_sha256": hashes,
    }
    (OUT / "reproducibility_report.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [f"# V4 reproducibility report", "",
             f"**Overall: {report['overall']}**  ({len(checks)-n_fail}/{len(checks)} checks passed)", "",
             f"Scope: {report['scope']}", "", "## Table 1 (frozen-feature controls, fixed-253)", "",
             "| source | mIoU | ARI | status |", "|---|---|---|---|"]
    for src, d in t1.items():
        gm, ga = d["got"]
        lines.append(f"| {src} | {gm:.4f} | {ga:.4f} | {d['status']} |")
    lines += ["", "## Table 2/3 (proposal route, RWTD full-256, permutation-invariant per-image)", "",
              "| variant | mIoU | ARI |", "|---|---|---|"]
    for k in ("core", "final", "single_oracle", "bank_upper"):
        lines.append(f"| {k} | {t23[k][0]:.4f} | {t23[k][1]:.4f} |")
    lines += ["", "## Reruns", ""]
    for k, v in reruns.items():
        lines.append(f"- {k}: {v}")
    (OUT / "reproducibility_report.md").write_text("\n".join(lines) + "\n")

    print(f"OVERALL: {report['overall']}  ({len(checks)-n_fail}/{len(checks)} checks)")
    for domain, name, st in checks:
        if st != "VERIFIED":
            print(f"  {st}: {domain}/{name}")
    print("WROTE", OUT / "reproducibility_report.md")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
