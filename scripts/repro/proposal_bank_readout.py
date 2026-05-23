#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_ROOT = REPO_ROOT / "paper"
FIG_ROOT = PAPER_ROOT / "figures"
TABLE_ROOT = PAPER_ROOT / "tables"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize the proposal-bank reproducibility readout.")
    parser.add_argument("--output-root", type=Path, required=True, help="Fresh output root for this notebook run.")
    return parser.parse_args()


def _parse_tabular_table(tex_path: Path) -> pd.DataFrame:
    def _clean(cell: str) -> str:
        cell = cell.strip().rstrip("\\").strip()
        cell = cell.replace(r"\sys{}", "ArchiTexture")
        cell = re.sub(r"~\\cite\{[^}]+\}", "", cell)
        cell = cell.replace("$", "")
        cell = cell.replace(r"\_", "_")
        cell = cell.replace(r"\%", "%")
        return cell

    lines = tex_path.read_text(encoding="utf-8").splitlines()
    rows: list[list[str]] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("\\") or "&" not in line:
            continue
        if line.startswith("%"):
            continue
        cells = [_clean(cell) for cell in line.split("&")]
        if len(cells) < 2:
            continue
        rows.append(cells)

    if not rows:
        raise ValueError(f"No table rows found in {tex_path}")

    header = rows[0]
    data = rows[1:]
    df = pd.DataFrame(data, columns=header)
    return df


def _copy_figure(src: Path, dst_dir: Path) -> Path:
    if not src.exists():
        raise FileNotFoundError(f"Missing figure asset: {src}")
    dst = dst_dir / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


def _write_table(df: pd.DataFrame, out_dir: Path, stem: str) -> dict[str, str]:
    out_csv = out_dir / f"{stem}.csv"
    out_md = out_dir / f"{stem}.md"
    df.to_csv(out_csv, index=False)

    def _cell(value: object) -> str:
        text = "" if value is None else str(value)
        return text.replace("|", "\\|")

    rows = [list(map(_cell, df.columns))]
    rows.extend([list(map(_cell, row)) for row in df.itertuples(index=False, name=None)])
    widths = [max(len(row[idx]) for row in rows) for idx in range(len(rows[0]))]

    def _format(row: list[str]) -> str:
        return "| " + " | ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(row)) + " |"

    md_lines = [_format(rows[0]), "| " + " | ".join("-" * width for width in widths) + " |"]
    md_lines.extend(_format(row) for row in rows[1:])
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {"csv": str(out_csv), "md": str(out_md)}


def main() -> int:
    args = parse_args()
    out_root = args.output_root.expanduser().resolve()
    if out_root.exists():
        shutil.rmtree(out_root)
    (out_root / "tables").mkdir(parents=True, exist_ok=True)
    (out_root / "figures").mkdir(parents=True, exist_ok=True)
    print(f"[proposal-bank] writing fresh readout to {out_root}")

    tables: dict[str, dict[str, str]] = {}
    table_specs = {
        "proposal_results": TABLE_ROOT / "proposal_results.tex",
        "oracle_recoverability": TABLE_ROOT / "oracle_recoverability.tex",
        "stld_oracles": TABLE_ROOT / "stld_oracles.tex",
    }
    for stem, tex_path in table_specs.items():
        df = _parse_tabular_table(tex_path)
        tables[stem] = _write_table(df, out_root / "tables", stem)
        print(f"[proposal-bank] wrote {stem}: {tables[stem]['csv']}")

    proposal_df = pd.read_csv(tables["proposal_results"]["csv"])
    headline_df = proposal_df[
        (proposal_df["Method"] == "ArchiTexture final")
        & (
            (
                (proposal_df["Benchmark"] == "RWTD")
                & (proposal_df["Evaluator / subset"] == "official invariant, full-256")
            )
            | (
                (proposal_df["Benchmark"] == "STLD")
                & (proposal_df["Evaluator / subset"] == "direct foreground, all-200")
            )
        )
    ][["Benchmark", "Evaluator / subset", "mIoU", "ARI"]].reset_index(drop=True)
    tables["headline_results"] = _write_table(headline_df, out_root / "tables", "headline_results")
    print(f"[proposal-bank] wrote headline_results: {tables['headline_results']['csv']}")

    figures = {}
    figure_specs = {
        "fig_consolidation_logic": FIG_ROOT / "fig_consolidation_logic.png",
        "fig_rwtd_case_gallery": FIG_ROOT / "fig_rwtd_case_gallery.png",
        "fig_stld_case_gallery": FIG_ROOT / "fig_stld_case_gallery.png",
    }
    for stem, src in figure_specs.items():
        figures[stem] = str(_copy_figure(src, out_root / "figures"))
        print(f"[proposal-bank] copied {stem}: {figures[stem]}")

    summary = {
        "run_root": str(out_root),
        "mode": "paper_assets_fallback",
        "tables": {
            **{key: {"source": str(table_specs[key]), **tables[key]} for key in table_specs},
            "headline_results": {"source": str(table_specs["proposal_results"]), **tables["headline_results"]},
        },
        "figures": figures,
        "source_note": (
            "This checkout does not ship the heavyweight retained proposal-bank artifact trees "
            "used by the final manuscript round, so the notebook mirrors the paper readout from "
            "the committed paper tables and figures in paper/."
        ),
    }
    (out_root / "repro_manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[proposal-bank] wrote manifest: {out_root / 'repro_manifest.json'}")

    summary_md = [
        "# Proposal-bank readout",
        "",
        f"- Output root: `{out_root}`",
        f"- Mode: `{summary['mode']}`",
        "",
        "## Tables",
    ]
    for stem in table_specs:
        summary_md.append(f"- `{stem}` -> `{tables[stem]['csv']}`")
    summary_md.append(f"- `headline_results` -> `{tables['headline_results']['csv']}`")
    summary_md.extend(["", "## Figures"])
    for stem in figure_specs:
        summary_md.append(f"- `{stem}` -> `{figures[stem]}`")
    summary_md.extend(["", summary["source_note"]])
    (out_root / "summary.md").write_text("\n".join(summary_md) + "\n", encoding="utf-8")
    print(f"[proposal-bank] wrote summary: {out_root / 'summary.md'}")

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
