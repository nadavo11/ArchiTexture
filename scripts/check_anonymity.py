#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


DEFAULT_PATTERNS = [
    r"Nadav|Ornstein|Shai|Avidan|Gal|Oren|TAU|Tel[- ]?Aviv|scientific-computing-user|nadavo11|rwtd-texture-miner",
    r"https?://|github\\.com|github\\.io|huggingface\\.co|wandb\\.ai|drive\\.google\\.com|dropbox\\.com|zenodo\\.org",
    r"/home/|/Users/|C:\\\\Users\\\\|/storage/|/mnt/|/scratch/|/cs/labs/|/vol/",
]


def load_allowlist(path: Path) -> list[re.Pattern[str]]:
    if not path.exists():
        return []
    text = path.read_text()
    pats: list[re.Pattern[str]] = []
    for m in re.finditer(r"pattern:\s*\"([^\"]+)\"", text):
        pats.append(re.compile(m.group(1), re.I))
    return pats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allowlist", type=Path, default=Path("artifacts/anonymity_audit/anonymity_allowlist.yml"))
    ap.add_argument("--root", type=Path, default=Path("."))
    args = ap.parse_args()

    allowlist = load_allowlist(args.allowlist)
    rg_cmd = [
        "rg",
        "-n",
        "--hidden",
        "--no-ignore",
        "-i",
        "|".join(DEFAULT_PATTERNS),
        str(args.root),
        "-g",
        "!**/.venv/**",
        "-g",
        "!**/outputs/**",
        "-g",
        "!**/datasets/**",
        "-g",
        "!**/.cache/**",
        "-g",
        "!**/__pycache__/**",
    ]
    proc = subprocess.run(rg_cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    matches = [ln for ln in proc.stdout.splitlines() if not any(p.search(ln) for p in allowlist)]
    if matches:
        print("\n".join(matches))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
