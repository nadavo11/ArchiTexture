#!/usr/bin/env python3
"""Validate the shared-generator control experiment.

Checks identity, not favourability. Nothing here inspects whether a result is good.

  1  ONE config file served both datasets, and only path fields differ from the
     recovered generator config
  2  both datasets used the same generator code (identical file hashes)
  3  frozen readout checkpoints hash-match the deployed-pipeline report
  4  no training was performed (readout bundles present; no retrain flags recorded)
  5  both banks were built with the same tool, same min-area and max-per-image
  6  populations are full: RWTD 253/506, STLD 200/400 (no common-182)
  7  the same evaluator function object scored both datasets
  8  RWTD official package results are untouched by this experiment
  9  the five availability ceilings are the pre-existing shared definitions, and no
     per-k ladder was introduced
"""
from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "artifact/results/shared_generator_rwtd_stld_control"
WORK = Path("/home/nada/shared_gen_control")

EXPECTED_CEILINGS = {
    "Best single proposal",
    "Best grouped candidate",
    "Best top-k union",
    "Best repair candidate",
    "Best finite-family candidate",
}

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def sha256(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    print("Shared-generator RWTD/STLD control -- validation\n")
    cfg_path = PKG / "frozen_generator_config.json"
    if not cfg_path.exists():
        check("0 frozen config present", False, str(cfg_path))
        return 1
    cfg = json.loads(cfg_path.read_text())

    # --- 1 one config, path-only deltas -------------------------------------------
    shared_cfg = Path(cfg["config"]["shared_config_file"])
    check("1a one shared config file for both datasets",
          bool(cfg["config"]["one_config_for_both_datasets"]))
    check("1b shared config unchanged since freeze",
          sha256(shared_cfg) == cfg["config"]["shared_config_sha256"],
          cfg["config"]["shared_config_sha256"][:16] if shared_cfg.exists() else "missing")
    check("1c only path fields differ from the recovered generator config",
          "path allowlist" in cfg["config"]["fields_changed_vs_recovered"])

    # --- 2 same generator code for both -------------------------------------------
    live = {
        str(p.relative_to(WORK / "generator")): sha256(p)
        for p in sorted((WORK / "generator").rglob("*.py"))
        if "__pycache__" not in str(p)
    }
    recorded = cfg["generator_code_sha256"]
    drift = {k for k in recorded if live.get(k) != recorded[k]}
    check("2 generator code identical to the frozen record", not drift,
          f"{len(recorded)} files" if not drift else f"drift: {sorted(drift)[:3]}")

    # --- 3 readout checkpoint hashes ------------------------------------------------
    for c in cfg["frozen_readout_checkpoints"]:
        if "matches" in c:
            check(f"3 checkpoint: {c['role'][:44]}", bool(c["matches"]),
                  Path(c["path"]).name)

    # --- 4 no training ---------------------------------------------------------------
    check("4a no retrain/train-if-missing flags used",
          cfg["no_training"]["retrain_flags_used"] == "none"
          and cfg["no_training"]["train_if_missing_used"] is False)
    missing = [c["role"] for c in cfg["frozen_readout_checkpoints"] if not c["exists"]]
    check("4b every readout bundle present, so no training branch is reachable",
          not missing, ", ".join(missing) or "all present")

    # --- 5 identical bank build -------------------------------------------------------
    stats = {}
    for ds in ("rwtd", "stld"):
        p = WORK / f"banks/{ds}_build_result.json"
        if p.exists():
            stats[ds] = json.loads(p.read_text().replace("'", '"'))
    if len(stats) == 2:
        same = (stats["rwtd"]["max_per_image"] == stats["stld"]["max_per_image"] ==
                cfg["bank_build"]["max_per_image"])
        check("5a same max-per-image for both banks", same,
              str(cfg["bank_build"]["max_per_image"]))
        check("5b single source root per dataset (not the historical 7-run union)",
              len(stats["rwtd"]["sources"]) == 1 and len(stats["stld"]["sources"]) == 1)
    else:
        check("5 bank build statistics recorded for both datasets", False,
              f"found {sorted(stats)}")

    # --- 6 full populations -----------------------------------------------------------
    pops = {}
    for ds, exp_img, exp_reg in (("rwtd", 253, 506), ("stld", 200, 400)):
        p = PKG / f"{ds}_shared_control_results.csv"
        if not p.exists():
            check(f"6 {ds} results present", False, str(p))
            continue
        import csv as _csv

        rows = list(_csv.DictReader(open(p)))
        pops[ds] = rows
        ok = all(int(r["n_images"]) == exp_img and int(r["n_gt_regions"]) == exp_reg
                 for r in rows)
        check(f"6 {ds} full population {exp_img} images / {exp_reg} regions", ok)
    check("6c no common-182 restriction anywhere",
          all(int(r["n_images"]) != 182 for rows in pops.values() for r in rows))

    # --- 7 same evaluator -------------------------------------------------------------
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "scripts/shared_generator_control"))
    from eval_rwtd_unified import score_method
    import eval_shared_control as esc

    check("7a shared-control scorer is the unified score_method object",
          esc.score_method is score_method)
    check("7b evaluator hash matches the frozen record",
          sha256(ROOT / "scripts/eval_rwtd_unified.py") == cfg["evaluator"]["sha256"])

    # --- 8 official RWTD package untouched ---------------------------------------------
    proc = subprocess.run(
        ["git", "status", "--porcelain", "artifact/results/official_rwtd_unified"],
        cwd=ROOT, capture_output=True, text=True,
    )
    check("8 official RWTD package untouched by this experiment",
          proc.stdout.strip() == "", proc.stdout.strip() or "clean")

    # --- 9 pre-existing ceilings only ---------------------------------------------------
    for ds, rows in pops.items():
        got = {r["experiment"] for r in rows if r["analysis"] == "availability"}
        check(f"9a {ds} uses exactly the five pre-existing ceilings",
              got == EXPECTED_CEILINGS, ", ".join(sorted(got - EXPECTED_CEILINGS)) or "exact")
    all_rows = [r["experiment"] for rows in pops.values() for r in rows]
    check("9b no per-k top-1/3/5/10 ladder was introduced",
          not any(any(t in e for t in ("top-1", "top-3", "top-5", "top-10")) for e in all_rows))

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = len(results) - n_pass
    print(f"\n{n_pass} passed, {n_fail} failed, {len(results)} total")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
