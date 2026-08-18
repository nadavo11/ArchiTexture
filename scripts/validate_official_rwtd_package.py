#!/usr/bin/env python3
"""Validate the official unified RWTD results package. Exits non-zero on any failure."""
from __future__ import annotations
import csv, hashlib, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT/"artifact/results/official_rwtd_unified"
ARCH = ROOT/"artifact/results/archive_legacy_evaluators"
fails: list[str] = []

def check(cond, msg):
    print(("  [PASS] " if cond else "  [FAIL] ") + msg)
    if not cond: fails.append(msg)

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

rows = list(csv.DictReader(open(PKG/"rwtd_all_experiments_unified.csv")))
man = json.load(open(PKG/"manifest.json"))

print("== row counts ==")
check(len(rows) == 23, f"exactly 23 official rows (got {len(rows)})")
for cat, n, label in (("feature", 8, "frozen-feature"), ("availability", 5, "GT-aided ceiling"),
                      ("automatic", 10, "automatic")):
    got = sum(r["analysis"] == cat for r in rows)
    check(got == n, f"exactly {n} {label} rows (got {got})")

print("== population ==")
check(all(int(r["n_images"]) == 253 for r in rows), "every row uses 253 images")
check(all(int(r["n_gt_regions"]) == 506 for r in rows), "every row uses 506 GT regions")
ids = [int(x) for x in (PKG/"rwtd_253_manifest.txt").read_text().split()]
check(len(ids) == 253 and len(set(ids)) == 253, "manifest holds 253 unique image IDs")
per = list(csv.DictReader(open(PKG/"rwtd_all_experiments_unified_per_region.csv")))
check(len(per) == 506, f"per-region file has 506 rows (got {len(per)})")
check(sorted({int(r['image_id']) for r in per}) == sorted(ids), "per-region IDs match the manifest")

print("== provenance ==")
check(man["n_experiments"] == 23 and man["status"] == "OFFICIAL", "manifest declares 23 OFFICIAL rows")
check(man["scorer"]["entry_point"] == "score_method"
      and man["scorer"]["path"] == "scripts/eval_rwtd_unified.py",
      "manifest names the canonical scorer")
check(sha(ROOT/"scripts/eval_rwtd_unified.py") == man["scorer"]["sha256"], "scorer hash matches manifest")
check(all(e["status"] == "OFFICIAL" for e in man["experiments"]), "every manifest experiment is OFFICIAL")
check(man["population"]["manifest_sha256"] ==
      hashlib.sha256((PKG/"rwtd_253_manifest.txt").read_bytes()).hexdigest(),
      "population manifest hash matches")

print("== no dependence on another evaluator ==")
src = (ROOT/"scripts/eval_rwtd_unified.py").read_text()
check("eval_no_agg_masks" in src, "scorer calls the released per-region implementation")
for bad in ("eval_rwtd_fixed_denominator", "eval_rwtd_complete_partitions", "rwtd_invariant_metrics",
            "evaluate_probe_partition", "compute_partition_metrics"):
    check(bad not in src, f"scorer does not import '{bad}'")
stale = [p.name for p in PKG.iterdir()
         if p.suffix in {".csv", ".json"} and "fixed_denominator" in p.name or "complete_partitions" in p.name]
check(not stale, f"no superseded evaluator output inside the package (found {stale})")

print("== checksums ==")
sums = {}
for line in (PKG/"SHA256SUMS").read_text().splitlines():
    h, n = line.split(maxsplit=1); sums[n.strip()] = h
ok = all(sha(PKG/n) == h for n, h in sums.items())
check(ok, f"all {len(sums)} package checksums validate")
present = {p.name for p in PKG.iterdir() if p.name != "SHA256SUMS"}
check(present == set(sums), "SHA256SUMS covers exactly the package files")
fmc = json.load(open(PKG/"feature_mask_checksums.json"))
check(fmc["n_masks"] == 2024, f"2024 feature masks checksummed (got {fmc['n_masks']})")

print("== legacy handling ==")
check(ARCH.is_dir() and (ARCH/"README.md").is_file(), "legacy archive exists with a README")
banner = "ARCHIVED — NOT FOR CURRENT PAPER RESULTS"
check(banner in (ARCH/"README.md").read_text(), "archive README carries the banner")
unbannered = [p.name for p in ARCH.glob("*.md") if p.name != "README.md" and banner not in p.read_text()]
check(not unbannered, f"every archived Markdown carries the banner (missing: {unbannered})")
check((ROOT/"artifact/results/README.md").is_file(), "artifact/results/README.md classifies the directory")
for s in ("scripts/eval_rwtd_fixed_denominator.py", "scripts/eval_rwtd_complete_partitions.py"):
    check("SUPERSEDED SCRIPT" in (ROOT/s).read_text(), f"{Path(s).name} is bannered")

print("== unsupported values are not marked official ==")
blob = (PKG/"rwtd_all_experiments_unified.csv").read_text() + (PKG/"manifest.json").read_text()
for v in ("0.8045", "0.7003", "0.0854", "0.9197", "0.8416", "0.4700", "0.6200"):
    check(v not in blob, f"unsupported value {v} absent from official results")

print()
if fails:
    print(f"VALIDATION FAILED — {len(fails)} check(s)"); sys.exit(1)
print("VALIDATION PASSED — official RWTD package is consistent")
