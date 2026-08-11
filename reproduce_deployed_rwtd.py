#!/usr/bin/env python3
"""Exact deployed RWTD acute-rescue reproduction entry point.

Validates asset hashes, (optionally) repoints the working-copy bundle path-strings, runs the exact
recovered deployed pipeline in Gal's packed openworldsam env, and compares outputs to the archived
deployed predictions. No retraining, no substitution.

Usage:
  python reproduce_deployed_rwtd.py --config configs/deployed_rwtd.yaml [--ids 134,176,...] [--repath] [--compare]
"""
from __future__ import annotations
import argparse, hashlib, os, pickle, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _expand(s, cfg):
    prev = None
    while prev != s:
        prev = s
        for k, v in cfg.items():
            if isinstance(v, str):
                s = s.replace("${%s}" % k, v)
    return s


def load_cfg(p: Path) -> dict:
    import yaml
    raw = yaml.safe_load(p.read_text())
    flat = {k: v for k, v in raw.items() if isinstance(v, str)}
    def walk(o):
        if isinstance(o, str):
            return _expand(o, flat)
        if isinstance(o, dict):
            return {k: walk(v) for k, v in o.items()}
        return o
    return walk(raw)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dir_content_digest(d: Path) -> str:
    """sorted 'name<TAB>sha256' manifest digest (matches PROPOSAL_BANK_MANIFEST convention)."""
    lines = []
    for f in sorted(d.iterdir()):
        if f.is_file():
            lines.append("%s\t%s" % (f.name, sha256_file(f)))
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


def validate(cfg) -> bool:
    ok = True
    for name, a in cfg["assets"].items():
        p = (ROOT / a["path"]) if not os.path.isabs(a["path"]) else Path(a["path"])
        if not p.exists():
            print("MISSING  %-20s %s" % (name, p)); ok = False; continue
        if "sha256" in a:
            got = sha256_file(p)
            m = got == a["sha256"]; ok &= m
            print("%-8s %-20s %s" % ("MATCH" if m else "MISMATCH", name, got[:16]))
        elif "content_digest" in a:
            got = dir_content_digest(p)
            m = got == a["content_digest"]; ok &= m
            print("%-8s %-20s %s (content digest)" % ("MATCH" if m else "MISMATCH", name, got[:16]))
        else:
            print("PRESENT  %-20s %s" % (name, p))
    return ok


def repath(cfg):
    """Repoint embedded v3_bundle_path in working-copy v4/v6/v8 (+rescue) to handoff v3 bundle."""
    A = cfg["assets"]
    v3 = str((ROOT / A["v3_bundle"]["path"]).resolve())
    for key in ("v4_bundle", "v6_bundle", "v8_bundle"):
        p = ROOT / A[key]["path"]
        d = pickle.load(open(p, "rb"))
        if d.get("v3_bundle_path") != v3:
            d["v3_bundle_path"] = v3
            pickle.dump(d, open(p, "wb"))
            print("repathed", key)
    rp = ROOT / A["rescue_bundle"]["path"]
    d = pickle.load(open(rp, "rb"))
    for k, val in (("ptd_v4_bundle", A["v4_bundle"]["path"]), ("ptd_v6_bundle", A["v6_bundle"]["path"]),
                   ("ptd_v8_bundle", A["v8_bundle"]["path"]), ("ptd_checkpoint", A["encoder"]["path"])):
        if k in d:
            d[k] = str((ROOT / val).resolve())
    pickle.dump(d, open(rp, "wb"))
    print("repathed rescue")


def run(cfg, ids: str | None, out: Path):
    A = cfg["assets"]
    def ap(x):
        return str((ROOT / x).resolve()) if not os.path.isabs(x) else x
    env = dict(os.environ)
    if cfg.get("pythonnousersite", True):
        env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONPATH"] = ap(cfg["code_pythonpath"])
    cmd = [ap(cfg["env_python"]), ap(cfg["runner"]),
           "--rwtd-root", ap(cfg["rwtd_root"]),
           "--dense-prompt-masks-root", ap(A["bank"]["path"]),
           "--v9-masks-root", ap(A["v9_masks"]["path"]),
           "--out-root", str(out),
           "--ptd-checkpoint", ap(A["encoder"]["path"]),
           "--ptd-v4-bundle", ap(A["v4_bundle"]["path"]),
           "--ptd-v6-bundle", ap(A["v6_bundle"]["path"]),
           "--ptd-v8-bundle", ap(A["v8_bundle"]["path"]),
           "--bundle-path", ap(A["rescue_bundle"]["path"]),
           "--bundle-metrics-json", ap(A["rescue_metrics"]["path"]),
           "--ptd-device", cfg.get("ptd_device", "cuda")]
    if ids:
        idf = out.parent / "ids.txt"; out.parent.mkdir(parents=True, exist_ok=True)
        idf.write_text("\n".join(i.strip() for i in ids.split(",")) + "\n")
        cmd += ["--image-ids-file", str(idf)]
    print("RUN:", " ".join(cmd))
    return subprocess.call(cmd, env=env)


def compare(cfg, out: Path) -> None:
    exp = ROOT / cfg["assets"]["expected_predictions"]["path"]
    md = next(out.rglob("masks"), None)
    if md is None:
        print("no output masks"); return
    same = diff = miss = 0
    for f in sorted(exp.glob("*.png")):
        o = md / f.name
        if not o.exists():
            continue
        if open(o, "rb").read() == open(f, "rb").read():
            same += 1
        else:
            diff += 1; print("DIFF", f.name)
    print("COMPARE vs archived predictions: byte_identical=%d differing=%d" % (same, diff))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--ids", type=str, default=None, help="comma-separated RWTD ids; omit for full 256")
    ap.add_argument("--out", type=Path, default=ROOT / "results/deployed_rwtd_repro")
    ap.add_argument("--repath", action="store_true", help="repoint working-copy bundle path-strings first")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--validate-only", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    print("== validate assets ==")
    if not validate(cfg):
        print("ASSET VALIDATION FAILED"); sys.exit(2)
    if a.validate_only:
        return
    if a.repath:
        repath(cfg)
    rc = run(cfg, a.ids, a.out)
    if rc != 0:
        print("runner exit", rc); sys.exit(rc)
    if a.compare:
        compare(cfg, a.out)


if __name__ == "__main__":
    main()
