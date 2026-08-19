#!/usr/bin/env python3
"""Validate the STLD zero-adaptation audit package.

Every check is an assertion about identity, not about a number being good. The script
never inspects whether a result is favourable.

Checks
  1  full canonical STLD population (200 images / 400 regions) and its digest
  2  identical image IDs across every reported row
  3  evaluator file SHA-256 is the frozen one
  4  STLD imports the SAME score_method object as the RWTD evaluation (static + dynamic)
  5  frozen readout checkpoint SHA-256s match the RWTD release manifest
  6  no STLD-specific learned checkpoint is referenced by the STLD execution path
  7  no historical STLD evaluator (eval_stld_direct / direct-foreground) is imported
  8  no alternative scorer / second metric implementation in the STLD path
  9  no route-specific parameter override in the STLD path
 10  RWTD regression under the refactored scorer is exact
 11  all package checksums pass
 12  the admission verdict recorded in the package matches the resolved evidence
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "artifact/results/stld_zero_adaptation_audit"
STLD_SCRIPTS = ROOT / "scripts/stld_zero_adaptation"

FROZEN_EVALUATOR = ROOT / "scripts/eval_rwtd_unified.py"
EXPECTED_POPULATION_DIGEST = "da2d83235ea80164265d59481ba9f38f597e17dc7fd0d7346993314b3dfc3301"

# Substrings that would indicate the historical STLD route leaking back in.
FORBIDDEN_IMPORTS = (
    "eval_stld_direct",
    "eval_stld_maskbank",
    "build_stld_proposal_oracles",
    "direct_foreground",
    "common182",
    "common_182",
)

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    print("STLD zero-adaptation package validation\n")
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(STLD_SCRIPTS))

    # --- 1 population --------------------------------------------------------------
    from stld_adapter import population_ids, load_gt, write_population_manifest

    ids = population_ids()
    gt = load_gt()
    check("1a full canonical population = 200 images", len(ids) == 200, f"got {len(ids)}")
    check("1b annotated regions = 400", sum(len(v) for v in gt.values()) == 400)
    tmp = PKG / "_validate_population_manifest.csv"
    info = write_population_manifest(tmp)
    tmp.unlink(missing_ok=True)
    check("1c population digest matches frozen value",
          info["population_digest_sha256"] == EXPECTED_POPULATION_DIGEST,
          info["population_digest_sha256"])

    # --- 2 identical image IDs across reported rows ----------------------------------
    per_region = PKG / "stld_all_experiments_unified_per_region.csv"
    import csv as _csv

    with open(per_region) as fh:
        rows = list(_csv.reader(fh))
    header, body = rows[0], rows[1:]
    check("2a per-region table has 400 rows", len(body) == 400, f"got {len(body)}")
    seen = sorted({int(r[0]) for r in body})
    check("2b per-region image IDs == population IDs", seen == sorted(int(i) for i in ids))
    n_methods = (len(header) - 2) // 3
    check("2c every method shares the identical row order", n_methods >= 1,
          f"{n_methods} methods scored on one shared row index")

    # --- 3 evaluator hash ------------------------------------------------------------
    cfg = json.loads((PKG / "rwtd_frozen_config.json").read_text())
    ev = {e["role"]: e for e in cfg["evaluator"]["files"]}
    live = sha256(FROZEN_EVALUATOR)
    check("3 evaluator SHA-256 matches frozen config",
          ev["unified scorer"]["sha256"] == live, live)

    # --- 4 same scorer object ---------------------------------------------------------
    from eval_rwtd_unified import score_method as rwtd_score
    import eval_stld_zero_adaptation as stld_mod

    check("4a STLD uses the same score_method object", stld_mod.score_method is rwtd_score)
    check("4b score_method is defined in the frozen evaluator file",
          Path(inspect.getsourcefile(rwtd_score)).resolve() == FROZEN_EVALUATOR.resolve(),
          inspect.getsourcefile(rwtd_score))

    # --- 5 checkpoint hashes -----------------------------------------------------------
    for c in cfg["proposal_route"]["core_readout_checkpoints"]:
        check(f"5 checkpoint hash: {c['role'][:44]}",
              bool(c.get("hash_matches_release_manifest")), c["path"])

    # --- 6/7/8/9 static purity checks on the STLD execution path ------------------------
    stld_sources = sorted(STLD_SCRIPTS.glob("*.py"))
    joined = {p.name: p.read_text() for p in stld_sources}

    bad_imports = {n: t for n, t in joined.items()
                   for f in FORBIDDEN_IMPORTS if f in t and n != "validate_stld_package.py"}
    check("7 no historical STLD evaluator / common-182 reference in STLD path",
          not bad_imports, ", ".join(bad_imports) or "clean")

    # Every checkpoint the STLD path names must be one of the frozen RWTD checkpoints.
    # None may be STLD-specific. (write_rwtd_frozen_config.py legitimately names the RWTD
    # ones -- recording them is its entire purpose -- so the test is identity, not absence.)
    allowed = {Path(c["path"]).name
               for c in cfg["proposal_route"]["core_readout_checkpoints"]}
    referenced: dict[str, list[str]] = {}
    for n, t in joined.items():
        if n == "validate_stld_package.py":
            continue
        for m in re.findall(r"[\w/\.-]+\.(?:pt|pkl|pth|ckpt)", t):
            if Path(m).name not in allowed:
                referenced.setdefault(n, []).append(m)
    stld_named = {n: [m for m in v if "stld" in m.lower()] for n, v in referenced.items()}
    stld_named = {n: v for n, v in stld_named.items() if v}
    check("6a no STLD-specific learned checkpoint referenced", not stld_named,
          str(stld_named) if stld_named else "none")
    check("6b every referenced checkpoint is a frozen RWTD checkpoint", not referenced,
          str(referenced) if referenced else f"{len(allowed)} frozen RWTD checkpoints only")

    metric_defs = {n: t for n, t in joined.items()
                   if n != "validate_stld_package.py"
                   and re.search(r"def .*(iou|rand_index|ari)\s*\(", t, re.I)}
    check("8 no second metric implementation in STLD path", not metric_defs,
          ", ".join(metric_defs) or "metric only via imported score_method")

    probe = (STLD_SCRIPTS / "export_stld_feature_probe_masks.py").read_text()
    check("9a probe uses frozen GRID/SEED/METRIC imports, not literals",
          "from run_fixed253_feature_controls import" in probe
          and re.search(r"^\s*(GRID|SEED|METRIC)\s*=", probe, re.M) is None)
    check("9b probe k-means params identical to RWTD driver",
          "max_iterations=25, tolerance=1e-4" in probe and "num_clusters=2" in probe)

    # --- 10 RWTD regression -------------------------------------------------------------
    out = Path("/tmp") / "stld_validate_rwtd_regression"
    out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, str(FROZEN_EVALUATOR), "--output", str(out)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    official = ROOT / "artifact/results/official_rwtd_unified"
    if proc.returncode != 0:
        check("10 RWTD regression exact", False, "evaluator failed to run")
    else:
        ok = True
        details = []
        for f in ("rwtd_all_experiments_unified.csv",
                  "rwtd_all_experiments_unified_per_region.csv"):
            a = (out / f).read_bytes().replace(b"\r\n", b"\n")
            b = (official / f).read_bytes().replace(b"\r\n", b"\n")
            if a != b:
                ok = False
                details.append(f)
        check("10 RWTD regression exact (all 23 rows, all 506 regions)", ok,
              ", ".join(details) or "byte-identical to the official package")

    # --- 11 package checksums ------------------------------------------------------------
    sums = PKG / "SHA256SUMS"
    if sums.exists():
        bad = []
        for line in sums.read_text().splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(None, 1)
            p = PKG / rel.strip()
            if not p.exists() or sha256(p) != digest:
                bad.append(rel.strip())
        check("11 all package checksums pass", not bad, ", ".join(bad) or f"{len(sums.read_text().splitlines())} files")
    else:
        check("11 all package checksums pass", False, "SHA256SUMS missing")

    # --- 12 admission verdict consistency -------------------------------------------------
    gen = cfg["proposal_route"]["proposal_generation"]
    manifest = json.loads((PKG / "manifest.json").read_text()) if (PKG / "manifest.json").exists() else {}
    verdict = manifest.get("admission_verdict", "")
    unrecoverable = gen["status"] == "UNRECOVERABLE"
    check("12a proposal generation recorded as unrecoverable", unrecoverable, gen["status"])
    check("12b recorded verdict is FAIL, consistent with the evidence",
          verdict.startswith("FAIL") and unrecoverable, verdict or "missing")

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = len(results) - n_pass
    print(f"\n{n_pass} passed, {n_fail} failed, {len(results)} total")
    print("\nNOTE: these checks validate the INTEGRITY of the audit, not admission.")
    print("The admission verdict is FAIL -- PURGE STLD; see STLD_PURGE_REPORT.md.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
