#!/usr/bin/env python3
"""Compute the RWTD-vs-STLD comparisons the experiment asks for.

Purely derived from the scored result tables. No new metric, no new oracle, no tuning.
Every quantity is a difference between two already-reported rows.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "artifact/results/shared_generator_rwtd_stld_control"

RAW = "Raw generator output (default merge)"
CORE = "Frozen readout: Stage-A core"
AUTO = "Frozen readout: Stage-A + safe repair"
BEST1 = "Best single proposal"
FAMILY = "Best finite-family candidate"
TOPK = "Best top-k union"
GROUP = "Best grouped candidate"
REPAIR = "Best repair candidate"


def load(ds: str) -> dict[str, dict]:
    p = PKG / f"{ds}_shared_control_results.csv"
    if not p.exists():
        return {}
    return {r["experiment"]: r for r in csv.DictReader(open(p))}


def val(d: dict, row: str, metric: str) -> float | None:
    r = d.get(row)
    return float(r[metric]) if r else None


def fmt(x: float | None, w: int = 8) -> str:
    return f"{x:{w}.4f}" if x is not None else " " * (w - 3) + "n/a"


def main() -> int:
    out: dict[str, dict] = {}
    for ds in ("rwtd", "stld"):
        d = load(ds)
        if not d:
            print(f"missing results for {ds}")
            continue
        e = {}
        for m in ("miou", "ari"):
            auto = val(d, AUTO, m)
            core = val(d, CORE, m)
            raw = val(d, RAW, m)
            b1 = val(d, BEST1, m)
            fam = val(d, FAMILY, m)
            e[m] = {
                "raw": raw, "core": core, "automatic": auto,
                "best_single": b1, "family_ceiling": fam,
                "topk_union": val(d, TOPK, m),
                "grouped": val(d, GROUP, m),
                "repair_candidate": val(d, REPAIR, m),
                "best_single_minus_raw": None if None in (b1, raw) else b1 - raw,
                "automatic_minus_raw": None if None in (auto, raw) else auto - raw,
                "best_single_minus_automatic": None if None in (b1, auto) else b1 - auto,
                "family_minus_automatic": None if None in (fam, auto) else fam - auto,
                "family_minus_best_single": None if None in (fam, b1) else fam - b1,
                "repair_gain_over_core": None if None in (auto, core) else auto - core,
            }
        out[ds] = e

    (PKG / "gap_analysis.json").write_text(json.dumps(out, indent=2) + "\n")

    print("\nGap comparison (same generator, same readout, same ceilings, same evaluator)\n")
    keys = [
        ("best_single_minus_raw", "best single  -  raw output"),
        ("automatic_minus_raw", "automatic    -  raw output"),
        ("best_single_minus_automatic", "best single  -  automatic   (selection gap)"),
        ("family_minus_automatic", "family ceil. -  automatic   (assembly gap)"),
        ("family_minus_best_single", "family ceil. -  best single (assembly headroom)"),
        ("repair_gain_over_core", "repair gain over Stage-A core"),
    ]
    for m in ("miou", "ari"):
        print(f"  [{m.upper()}]{'':<34}{'RWTD':>10}{'STLD':>10}{'STLD-RWTD':>12}")
        for k, label in keys:
            a = out.get("rwtd", {}).get(m, {}).get(k)
            b = out.get("stld", {}).get(m, {}).get(k)
            d = None if None in (a, b) else b - a
            print(f"    {label:<40}{fmt(a,10)}{fmt(b,10)}{fmt(d,12)}")
        print()
    print(f"wrote {PKG / 'gap_analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
