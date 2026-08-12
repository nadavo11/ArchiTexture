#!/usr/bin/env python3
"""Reproduce the WACV main tables from released frozen artifacts.

This entry point performs no training and needs no forensic working tree.  It
validates all declared inputs, recomputes the fixed-253 feature means, copies the
released proposal/statistical tables into a fresh output directory, and records
input hashes plus blocked historical-retraining studies.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"Released result is empty: {path}")
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def feature_means() -> dict[str, tuple[float, float, int]]:
    base = ROOT / "outputs/rebuttal"
    values: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in read_csv(base / "feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv"):
        values[row["source"]].append((float(row["miou"]), float(row["ari"])))
    for name, directory in (
        ("dinov3", "feature_probe_controls_rwtd_fixed253_dinov3"),
        ("sam2.1-large", "feature_probe_controls_rwtd_fixed253_addamodel"),
        ("mask2former", "feature_probe_controls_rwtd_fixed253_mask2former"),
    ):
        for row in read_csv(base / directory / "per_sample_metrics.csv"):
            values[name].append((float(row["miou"]), float(row["ari"])))
    return {
        name: (
            float(np.mean([pair[0] for pair in pairs])),
            float(np.mean([pair[1] for pair in pairs])),
            len(pairs),
        )
        for name, pairs in values.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/wacv_main.yaml")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_root = ROOT / config["output_root"]
    output_root.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, object]] = []
    hashes: dict[str, str] = {}
    for relative in config["required_artifacts"]:
        path = ROOT / relative
        status = "PASS" if path.is_file() else "FAIL"
        checks.append({"check": "required_artifact", "item": relative, "status": status})
        if path.is_file():
            hashes[relative] = sha256(path)

    means = feature_means()
    table1: list[dict[str, object]] = []
    tolerance = float(config["tables"]["table1_feature_clustering"]["tol"])
    for source, expected in config["tables"]["table1_feature_clustering"]["expected"].items():
        observed = means.get(source)
        passed = observed is not None and observed[2] == 253 and abs(observed[0] - expected[0]) <= tolerance and abs(observed[1] - expected[1]) <= tolerance
        checks.append({"check": "feature_mean", "item": source, "status": "PASS" if passed else "FAIL"})
        table1.append({
            "source": source,
            "miou": None if observed is None else round(observed[0], 4),
            "ari": None if observed is None else round(observed[1], 4),
            "n": None if observed is None else observed[2],
            "status": "PASS" if passed else "FAIL",
        })
    write_csv(output_root / "table1_feature_clustering.csv", table1)

    released_tables = {
        "table2_proposal_availability.csv": config["tables"]["table2_proposal_availability"]["source"],
        "table3_automatic_methods.csv": config["tables"]["table3_automatic_methods"]["source"],
        "bootstrap_intervals.csv": config["tables"]["paired_intervals"]["source"],
        "failure_audit.csv": config["tables"]["failure_audit"]["source"],
    }
    for name, relative in released_tables.items():
        source = ROOT / relative
        try:
            read_csv(source)
            shutil.copyfile(source, output_root / name)
            status = "PASS"
        except (FileNotFoundError, RuntimeError):
            status = "FAIL"
        checks.append({"check": "released_table", "item": relative, "status": status})

    failed = [check for check in checks if check["status"] == "FAIL"]
    report = {
        "overall": "PASS" if not failed else "FAIL",
        "command_scope": "frozen released predictions/results; no retraining",
        "config": str(config_path.relative_to(ROOT)),
        "checks": checks,
        "artifact_sha256": hashes,
        "blocked_historical_experiments": config["blocked_experiments"],
    }
    (output_root / "reproduction_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# WACV main-table reproduction",
        "",
        f"**Overall: {report['overall']}** ({len(checks) - len(failed)}/{len(checks)} checks passed)",
        "",
        "This command reproduces the main released analyses from frozen predictions/results; it does not retrain historical readouts.",
        "",
        "## Historical studies intentionally unavailable",
        "",
    ] + [f"- {item}" for item in config["blocked_experiments"]]
    (output_root / "REPRODUCTION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"OVERALL: {report['overall']} ({len(checks) - len(failed)}/{len(checks)} checks passed)")
    print(f"WROTE {output_root.relative_to(ROOT)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
