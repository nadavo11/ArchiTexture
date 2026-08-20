#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from texow_sam.datasets.rwtd import RWTDDataset
from texow_sam.utils.io import load_yaml


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Publish RWTD run outputs to a static GitHub Pages folder with prompt-level visual inspection."
    )
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--run_id", type=str, required=True)
    p.add_argument(
        "--site_root",
        type=Path,
        default=Path("/home/galoren/rwtd_miner_public_site"),
        help="Path to the GitHub Pages working tree",
    )
    p.add_argument(
        "--page_slug",
        type=str,
        default=None,
        help="Output page folder under site_root (default: texow_sam_<run_id>)",
    )
    p.add_argument(
        "--title",
        type=str,
        default="TexOW-SAM VLM-Freeform OpenWorldSAM RWTD",
    )
    p.add_argument(
        "--method",
        type=str,
        default="VLM freeform texture descriptions -> OpenWorldSAM sentence prompts -> merged regions",
    )
    p.add_argument(
        "--csv_name",
        type=str,
        default="rwtd_metrics.csv",
    )
    p.add_argument(
        "--texturesam_nonagg",
        type=float,
        default=0.47,
    )
    p.add_argument(
        "--texturesam_agg",
        type=float,
        default=0.75,
    )
    return p.parse_args()


@dataclass
class RunPaths:
    run_root: Path
    eval_summary: Path
    metrics_csv: Path
    masks: Path
    edges: Path
    visuals: Path
    explain: Path
    prompt_masks: Path
    labels_npy: Path


def _must_exist(path: Path, msg: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{msg}: {path}")


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        return float(s)
    except Exception:
        return None


def _to_int(v: Any) -> int | None:
    if v is None:
        return None
    s = str(v).strip()
    if s == "":
        return None
    try:
        return int(float(s))
    except Exception:
        return None


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(dict(r))
    return rows


def _numeric_id(image_id: str) -> tuple[int, str]:
    # rwtd_123 -> 123 for deterministic sorting
    parts = image_id.split("_")
    if parts and parts[-1].isdigit():
        return int(parts[-1]), image_id
    return 10**9, image_id


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_run_paths(cfg: dict[str, Any], run_id: str, csv_name: str) -> RunPaths:
    run_root = Path(cfg["paths"]["out_dir"]).expanduser() / "rwtd_runs" / run_id
    paths = RunPaths(
        run_root=run_root,
        eval_summary=run_root / "eval_summary.json",
        metrics_csv=run_root / csv_name,
        masks=run_root / "masks",
        edges=run_root / "edges",
        visuals=run_root / "visuals",
        explain=run_root / "explainability",
        prompt_masks=run_root / "prompt_masks",
        labels_npy=run_root / "labels_npy",
    )
    _must_exist(paths.run_root, "Run root not found")
    _must_exist(paths.eval_summary, "Missing eval summary. Run scripts/eval_rwtd.py first")
    _must_exist(paths.metrics_csv, "Missing RWTD metrics CSV. Run scripts/eval_rwtd.py first")
    _must_exist(paths.masks, "Missing masks directory")
    _must_exist(paths.edges, "Missing edges directory")
    _must_exist(paths.visuals, "Missing visuals directory")
    _must_exist(paths.explain, "Missing explainability directory")
    _must_exist(paths.prompt_masks, "Missing prompt_masks directory")
    return paths


def _copy_assets_to_page(
    page_root: Path,
    run_paths: RunPaths,
    rwtd_ds: RWTDDataset,
    image_ids: set[str],
) -> None:
    # Predictions and diagnostics
    _copy_tree(run_paths.masks, page_root / "predictions" / "masks")
    _copy_tree(run_paths.edges, page_root / "predictions" / "edges")
    _copy_tree(run_paths.prompt_masks, page_root / "predictions" / "prompt_masks")
    _copy_tree(run_paths.visuals, page_root / "visuals")
    _copy_tree(run_paths.explain, page_root / "explainability")
    _copy_tree(run_paths.labels_npy, page_root / "labels_npy")

    # Originals and GT masks copied from RWTD for self-contained page.
    originals_dir = page_root / "originals"
    gt_dir = page_root / "gt_masks"
    originals_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    by_id = {it.image_id: it for it in rwtd_ds.items}
    for image_id in sorted(image_ids, key=_numeric_id):
        item = by_id.get(image_id)
        if item is None:
            continue
        if item.image_path.exists():
            shutil.copy2(item.image_path, originals_dir / f"{image_id}{item.image_path.suffix.lower()}")
        if item.mask_path is not None and item.mask_path.exists():
            shutil.copy2(item.mask_path, gt_dir / f"{image_id}{item.mask_path.suffix.lower()}")


def _find_first(path_no_ext: Path, exts: list[str]) -> str | None:
    for ext in exts:
        p = path_no_ext.with_suffix(ext)
        if p.exists():
            return p.name
    return None


def _prompt_masks_for_image(prompt_masks_dir: Path, image_id: str) -> list[str]:
    out = [p.name for p in prompt_masks_dir.glob(f"{image_id}_p*_m*.png")]
    # sort by pXX then mYY
    return sorted(out)


def _build_results_payload(
    run_id: str,
    title: str,
    method: str,
    texturesam_nonagg: float,
    texturesam_agg: float,
    summary: dict[str, Any],
    metric_rows: list[dict[str, str]],
    page_root: Path,
) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    pred_masks_dir = page_root / "predictions" / "masks"
    pred_edges_dir = page_root / "predictions" / "edges"
    prompt_masks_dir = page_root / "predictions" / "prompt_masks"
    visuals_dir = page_root / "visuals"
    explain_dir = page_root / "explainability"
    originals_dir = page_root / "originals"
    gt_dir = page_root / "gt_masks"

    for row in sorted(metric_rows, key=lambda r: _numeric_id(str(r.get("image_id", "")))):
        image_id = str(row.get("image_id", "")).strip()
        if not image_id:
            continue

        explain = _read_json(explain_dir / f"{image_id}.json")
        vlm_info = explain.get("vlm_freeform", {}) if isinstance(explain, dict) else {}
        textures = vlm_info.get("textures", [])
        if not isinstance(textures, list):
            textures = []

        selected_prompts = explain.get("selected_prompts", []) if isinstance(explain, dict) else []
        if not isinstance(selected_prompts, list):
            selected_prompts = []
        selected_prompt_texts = [str(p.get("prompt", "")).strip() for p in selected_prompts if str(p.get("prompt", "")).strip()]

        merge = explain.get("merge", {}) if isinstance(explain, dict) else {}
        prompt_stats = merge.get("prompt_stats", []) if isinstance(merge, dict) else []
        if not isinstance(prompt_stats, list):
            prompt_stats = []

        orig_name = _find_first(originals_dir / image_id, [".jpg", ".png", ".jpeg", ".bmp"])
        gt_name = _find_first(gt_dir / image_id, [".png", ".jpg", ".jpeg", ".bmp"])
        pm_montage = f"{image_id}_prompt_montage.png"
        pm_montage_rel = f"predictions/prompt_masks/{pm_montage}" if (prompt_masks_dir / pm_montage).exists() else None
        pm_list = _prompt_masks_for_image(prompt_masks_dir, image_id)

        sample = {
            "image_id": image_id,
            "iou": _to_float(row.get("iou")),
            "iou_inv": _to_float(row.get("iou_inv")),
            "iou_inv_robust": _to_float(row.get("iou_inv_robust")),
            "used_inversion": _to_int(row.get("used_inversion")),
            "dice": _to_float(row.get("dice")),
            "dice_inv_robust": _to_float(row.get("dice_inv_robust")),
            "boundary_f1": _to_float(row.get("boundary_f1")),
            "ari": _to_float(row.get("ari")),
            "oracle_agg_iou_inv_robust": _to_float(row.get("oracle_agg_iou_inv_robust")),
            "pred_fg_ratio": _to_float(row.get("pred_fg_ratio")),
            "gt_fg_ratio": _to_float(row.get("gt_fg_ratio")),
            "num_prompts": _to_int(explain.get("selection", {}).get("num_prompts") if isinstance(explain, dict) else None),
            "vlm_backend": str(vlm_info.get("backend", "")),
            "vlm_available": bool(explain.get("selection", {}).get("vlm_available", False)) if isinstance(explain, dict) else False,
            "vlm_parse_ok": bool(vlm_info.get("parse_ok", False)),
            "num_regions_vlm": _to_int(vlm_info.get("num_regions")),
            "texture_descriptions": [str(t) for t in textures],
            "selected_prompts": selected_prompt_texts,
            "prompt_stats": prompt_stats,
            "prompt_montage": pm_montage_rel,
            "prompt_masks": [f"predictions/prompt_masks/{n}" for n in pm_list],
            "original": f"originals/{orig_name}" if orig_name else None,
            "gt_mask": f"gt_masks/{gt_name}" if gt_name else None,
            "pred_mask": f"predictions/masks/{image_id}.png" if (pred_masks_dir / f"{image_id}.png").exists() else None,
            "pred_edge": f"predictions/edges/{image_id}.png" if (pred_edges_dir / f"{image_id}.png").exists() else None,
            "overlay_binary": f"visuals/{image_id}_binary_overlay.png" if (visuals_dir / f"{image_id}_binary_overlay.png").exists() else None,
            "overlay_edges": f"visuals/{image_id}_edges_overlay.png" if (visuals_dir / f"{image_id}_edges_overlay.png").exists() else None,
            "overlay_labels": f"visuals/{image_id}_labels_overlay.png" if (visuals_dir / f"{image_id}_labels_overlay.png").exists() else None,
            "labels_color": f"visuals/{image_id}_labels_color.png" if (visuals_dir / f"{image_id}_labels_color.png").exists() else None,
            "explainability_json": f"explainability/{image_id}.json" if (explain_dir / f"{image_id}.json").exists() else None,
        }
        samples.append(sample)

    payload = {
        "run_id": run_id,
        "title": title,
        "method": method,
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "reference": {
            "texturesam_non_agg_miou": float(texturesam_nonagg),
            "texturesam_agg_miou": float(texturesam_agg),
            "note": "TextureSAM reference values provided by user context.",
        },
        "notes": {
            "oracle_aggregation": "oracle_agg_* metrics are GT-guided upper bounds and are not deployable inference scores.",
            "vlm_mode": "This run uses vlm_freeform prompts. If backend is heuristic, text descriptions are deterministic non-LLM estimates.",
        },
        "samples": samples,
    }
    return payload


def _build_index_html(title: str) -> str:
    # Kept as a self-contained static single page.
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate" />
  <meta http-equiv="Pragma" content="no-cache" />
  <meta http-equiv="Expires" content="0" />
  <title>{title}</title>
  <style>
    :root {{
      --bg:#f2f7fb; --panel:#fff; --ink:#0f2337; --muted:#586d81; --line:#d5e0eb;
      --accent:#0f5fa8; --good:#0b8e4f; --bad:#a43a3a;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; background:linear-gradient(140deg,#eef4fa,#f8fbff); color:var(--ink); font-family: "Avenir Next","Segoe UI",system-ui,sans-serif; }}
    .wrap {{ max-width: 1800px; margin: 0 auto; padding: 14px; }}
    .hero {{ background:linear-gradient(110deg,#082b49,#0f5fa8 58%,#108087); color:#fff; border-radius:14px; padding:14px; }}
    .hero h1 {{ margin:0 0 6px; font-size:26px; }}
    .hero p {{ margin:0; font-size:13px; color:#d8eeff; }}
    .links {{ margin-top:8px; display:flex; gap:8px; flex-wrap:wrap; }}
    .btn {{ display:inline-flex; align-items:center; justify-content:center; height:33px; padding:0 12px; border-radius:8px; border:1px solid #ffffff3d; text-decoration:none; color:#fff; background:#ffffff14; font-size:12px; }}
    .btn:hover {{ background:#ffffff22; }}
    .cards {{ margin-top:10px; display:grid; grid-template-columns:repeat(7,minmax(120px,1fr)); gap:8px; }}
    .card {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:8px 10px; }}
    .k {{ font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }}
    .v {{ margin-top:4px; font-size:22px; font-weight:700; line-height:1.05; }}
    .d {{ margin-top:3px; font-size:11px; color:var(--muted); }}
    .good {{ color:var(--good); }}
    .bad {{ color:var(--bad); }}
    .controls {{ position:sticky; top:8px; z-index:5; margin-top:10px; background:#ffffffdd; backdrop-filter:blur(4px); border:1px solid var(--line); border-radius:10px; padding:8px; display:grid; grid-template-columns:repeat(6,minmax(130px,1fr)); gap:8px; }}
    label {{ display:flex; flex-direction:column; gap:4px; font-size:11px; color:var(--muted); }}
    input,select {{ height:32px; border:1px solid var(--line); border-radius:8px; padding:4px 8px; background:#fff; color:var(--ink); }}
    .meta {{ margin:8px 2px; color:var(--muted); font-size:12px; display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap; }}
    .grid {{ display:grid; gap:10px; }}
    .sample {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px; }}
    .top {{ display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:8px; }}
    .id {{ font-weight:700; font-size:14px; }}
    .m {{ display:flex; gap:8px; flex-wrap:wrap; color:var(--muted); font-size:12px; }}
    .m b {{ color:var(--ink); }}
    .quad {{ display:grid; grid-template-columns:repeat(8,minmax(0,1fr)); gap:7px; }}
    .panel {{ border:1px solid var(--line); border-radius:8px; overflow:hidden; background:#f4f9ff; }}
    .panel .t {{ padding:5px 7px; font-size:10px; color:var(--muted); border-bottom:1px solid var(--line); background:#fff; }}
    .panel img {{ width:100%; display:block; aspect-ratio:1 / 1; object-fit:contain; background:#edf4fb; }}
    .desc {{ margin-top:8px; display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
    .box {{ border:1px solid var(--line); border-radius:8px; padding:8px; background:#fbfdff; }}
    .box h4 {{ margin:0 0 6px; font-size:12px; }}
    .box .sub {{ margin-top:4px; color:var(--muted); font-size:11px; }}
    .list {{ margin:0; padding-left:18px; font-size:12px; }}
    .list li {{ margin:2px 0; }}
    .prompts {{ display:flex; flex-wrap:wrap; gap:6px; }}
    .chip {{ border:1px solid var(--line); border-radius:999px; padding:3px 8px; font-size:11px; background:#f4f9ff; }}
    .prompt-grid {{ display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:6px; margin-top:6px; }}
    .pm {{ border:1px solid var(--line); border-radius:7px; overflow:hidden; background:#fff; }}
    .pm img {{ width:100%; display:block; aspect-ratio:1/1; object-fit:contain; background:#edf4fb; }}
    .pm .c {{ font-size:10px; color:var(--muted); text-align:center; padding:3px; border-top:1px solid var(--line); }}
    .empty {{ margin-top:10px; border:1px dashed var(--line); border-radius:10px; padding:14px; color:var(--muted); background:#fff; }}
    @media (max-width: 1500px) {{ .cards {{ grid-template-columns:repeat(4,minmax(130px,1fr)); }} .quad {{ grid-template-columns:repeat(4,minmax(0,1fr)); }} .prompt-grid {{ grid-template-columns:repeat(4,minmax(0,1fr)); }} }}
    @media (max-width: 980px) {{ .cards,.controls {{ grid-template-columns:repeat(2,minmax(130px,1fr)); }} .quad,.desc,.prompt-grid {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} .hero h1 {{ font-size:22px; }} }}
    @media (max-width: 640px) {{ .quad,.desc,.prompt-grid {{ grid-template-columns:1fr; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <h1>{title}</h1>
      <p>Per-image view includes selected texture descriptions, per-prompt masks, merged labels, edges, and binary masks.</p>
      <div class="links">
        <a class="btn" href="../index.html">Home</a>
        <a class="btn" href="./results.json">Results JSON</a>
        <a class="btn" href="./metrics/rwtd_metrics.csv">Per-image CSV</a>
        <a class="btn" href="./eval_summary.json">Eval Summary</a>
      </div>
    </section>

    <section class="cards" id="cards"></section>
    <section class="controls">
      <label>Search image ID<input id="q_id" type="text" placeholder="rwtd_16" /></label>
      <label>Sort
        <select id="q_sort">
          <option value="rob_asc">Robust IoU (low to high)</option>
          <option value="rob_desc">Robust IoU (high to low)</option>
          <option value="bnd_asc">Boundary F1 (low to high)</option>
          <option value="bnd_desc">Boundary F1 (high to low)</option>
          <option value="id">Image ID</option>
        </select>
      </label>
      <label>Min robust IoU<input id="q_min" type="number" min="0" max="1" step="0.01" value="0" /></label>
      <label>Max robust IoU<input id="q_max" type="number" min="0" max="1" step="0.01" value="1" /></label>
      <label>Rows<input id="q_n" type="number" min="1" max="256" step="1" value="24" /></label>
      <label>Only inversion-used<input id="q_inv" type="checkbox" /></label>
    </section>

    <div class="meta">
      <div id="count">Loading...</div>
      <div id="meta">Loading...</div>
    </div>
    <section class="grid" id="grid"><div class="empty">Loading results...</div></section>
  </div>

  <script>
    const el = {{
      cards: document.getElementById('cards'),
      id: document.getElementById('q_id'),
      sort: document.getElementById('q_sort'),
      min: document.getElementById('q_min'),
      max: document.getElementById('q_max'),
      n: document.getElementById('q_n'),
      inv: document.getElementById('q_inv'),
      count: document.getElementById('count'),
      meta: document.getElementById('meta'),
      grid: document.getElementById('grid'),
    }};
    const state = {{ payload:null, rows:[] }};

    function fmt(x, d=3) {{
      if (x === null || x === undefined || Number.isNaN(Number(x))) return 'n/a';
      return Number(x).toFixed(d);
    }}

    function esc(s) {{
      return String(s || '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
    }}

    function renderCards() {{
      const p = state.payload || {{}};
      const s = p.summary || {{}};
      const ref = p.reference || {{}};
      const mRob = Number(s.mean_robust_iou || 0);
      const mB = Number(s.mean_boundary_f1 || 0);
      const mRaw = Number(s.mean_iou || 0);
      const mAgg = Number(s.mean_oracle_agg_iou_inv_robust || s.mean_agg_iou_inv_robust || 0);
      const tsNon = Number(ref.texturesam_non_agg_miou || 0.47);
      const tsAgg = Number(ref.texturesam_agg_miou || 0.75);
      const dNon = mRob - tsNon;
      const dAgg = mAgg - tsAgg;
      const cards = [
        {{k:'Mean IoU (raw)', v:fmt(mRaw,4), d:'No inversion handling'}},
        {{k:'Mean IoU (robust)', v:fmt(mRob,4), d:`vs TextureSAM 0.47: ${{(dNon>=0?'+':'') + dNon.toFixed(4)}}`, cls:dNon>=0?'good':'bad'}},
        {{k:'Mean Boundary F1@2px', v:fmt(mB,4), d:'Boundary quality signal'}},
        {{k:'Oracle Agg Robust IoU', v:fmt(mAgg,4), d:`vs TextureSAM agg 0.75: ${{(dAgg>=0?'+':'') + dAgg.toFixed(4)}}`, cls:dAgg>=0?'good':'bad'}},
        {{k:'Median robust IoU', v:fmt(s.median_robust_iou,4), d:`Std ${{fmt(s.std_robust_iou,4)}}`}},
        {{k:'Images', v:String(s.num_rows || state.rows.length), d:`Run ${{p.run_id || ''}}`}},
        {{k:'VLM mode', v:'freeform', d:'Prompt text + per-prompt masks'}}
      ];
      el.cards.innerHTML = cards.map(c => `<div class="card"><div class="k">${{c.k}}</div><div class="v ${{c.cls||''}}">${{c.v}}</div><div class="d ${{c.cls||''}}">${{c.d}}</div></div>`).join('');
      el.meta.textContent = `Method: ${{p.method || ''}} | Note: oracle aggregation is a GT-guided upper bound.`;
    }}

    function renderRows() {{
      const needle = String(el.id.value || '').trim().toLowerCase();
      const sort = el.sort.value;
      const min = Number(el.min.value || 0);
      const max = Number(el.max.value || 1);
      const lim = Math.max(1, Math.min(256, Number(el.n.value || 24)));
      const invOnly = !!el.inv.checked;

      let rows = state.rows.filter(r => {{
        const rob = Number(r.iou_inv_robust || 0);
        if (needle && !String(r.image_id || '').toLowerCase().includes(needle)) return false;
        if (rob < min || rob > max) return false;
        if (invOnly && Number(r.used_inversion || 0) !== 1) return false;
        return true;
      }});

      if (sort === 'rob_desc') rows.sort((a,b)=>Number(b.iou_inv_robust||0)-Number(a.iou_inv_robust||0));
      if (sort === 'rob_asc') rows.sort((a,b)=>Number(a.iou_inv_robust||0)-Number(b.iou_inv_robust||0));
      if (sort === 'bnd_desc') rows.sort((a,b)=>Number(b.boundary_f1||0)-Number(a.boundary_f1||0));
      if (sort === 'bnd_asc') rows.sort((a,b)=>Number(a.boundary_f1||0)-Number(b.boundary_f1||0));
      if (sort === 'id') rows.sort((a,b)=>String(a.image_id||'').localeCompare(String(b.image_id||''), undefined, {{numeric:true}}));

      const shown = rows.slice(0, lim);
      el.count.textContent = `Showing ${{shown.length}} / ${{rows.length}} filtered (${{state.rows.length}} total)`;
      if (!shown.length) {{
        el.grid.innerHTML = '<div class="empty">No samples match current filters.</div>';
        return;
      }}

      el.grid.innerHTML = shown.map((s) => {{
        const texList = Array.isArray(s.texture_descriptions) ? s.texture_descriptions : [];
        const selList = Array.isArray(s.selected_prompts) ? s.selected_prompts : [];
        const pms = Array.isArray(s.prompt_masks) ? s.prompt_masks.slice(0, 12) : [];
        const ps = Array.isArray(s.prompt_stats) ? s.prompt_stats : [];
        const texHtml = texList.length ? `<ol class="list">${{texList.map(t=>`<li>${{esc(t)}}</li>`).join('')}}</ol>` : '<div class="sub">No texture descriptions found.</div>';
        const selHtml = selList.length ? `<div class="prompts">${{selList.map(t=>`<span class="chip">${{esc(t)}}</span>`).join('')}}</div>` : '<div class="sub">No selected prompts.</div>';
        const statsHtml = ps.length ? `<div class="sub">${{ps.map(p=>`L${{p.label_id}} area=${{p.mask_area}}`).join(' | ')}}</div>` : '';
        const pmHtml = pms.length ? `<div class="prompt-grid">${{pms.map((u,i)=>`<div class="pm"><img loading="lazy" src="${{u}}" alt="prompt mask ${{i+1}}" /><div class="c">p${{i+1}}</div></div>`).join('')}}</div>` : '<div class="sub">No per-prompt masks.</div>';
        const montage = s.prompt_montage ? `<div class="panel"><div class="t">Prompt montage</div><img loading="lazy" src="${{s.prompt_montage}}" alt="${{s.image_id}} prompt montage" /></div>` : '';
        return `
          <article class="sample">
            <div class="top">
              <div class="id">${{esc(s.image_id)}}</div>
              <div class="m">
                <span>IoU <b>${{fmt(s.iou,4)}}</b></span>
                <span>IoU(inv) <b>${{fmt(s.iou_inv,4)}}</b></span>
                <span>Robust <b>${{fmt(s.iou_inv_robust,4)}}</b></span>
                <span>BoundaryF1 <b>${{fmt(s.boundary_f1,4)}}</b></span>
                <span>ARI <b>${{fmt(s.ari,4)}}</b></span>
                <span>OracleAgg <b>${{fmt(s.oracle_agg_iou_inv_robust,4)}}</b></span>
                <span>inv-used <b>${{Number(s.used_inversion||0)}}</b></span>
              </div>
            </div>
            <div class="quad">
              <div class="panel"><div class="t">Original</div>${{s.original ? `<img loading="lazy" src="${{s.original}}" alt="${{s.image_id}} original" />` : ''}}</div>
              <div class="panel"><div class="t">GT</div>${{s.gt_mask ? `<img loading="lazy" src="${{s.gt_mask}}" alt="${{s.image_id}} gt" />` : ''}}</div>
              <div class="panel"><div class="t">Pred mask</div>${{s.pred_mask ? `<img loading="lazy" src="${{s.pred_mask}}" alt="${{s.image_id}} mask" />` : ''}}</div>
              <div class="panel"><div class="t">Pred edge</div>${{s.pred_edge ? `<img loading="lazy" src="${{s.pred_edge}}" alt="${{s.image_id}} edge" />` : ''}}</div>
              <div class="panel"><div class="t">Binary overlay</div>${{s.overlay_binary ? `<img loading="lazy" src="${{s.overlay_binary}}" alt="${{s.image_id}} overlay binary" />` : ''}}</div>
              <div class="panel"><div class="t">Edge overlay</div>${{s.overlay_edges ? `<img loading="lazy" src="${{s.overlay_edges}}" alt="${{s.image_id}} overlay edges" />` : ''}}</div>
              <div class="panel"><div class="t">Label overlay</div>${{s.overlay_labels ? `<img loading="lazy" src="${{s.overlay_labels}}" alt="${{s.image_id}} overlay labels" />` : ''}}</div>
              ${{montage}}
            </div>
            <div class="desc">
              <div class="box">
                <h4>VLM texture definitions</h4>
                ${{texHtml}}
                <div class="sub">backend=${{esc(s.vlm_backend || '')}}, parse_ok=${{s.vlm_parse_ok ? 'true' : 'false'}}, num_regions=${{s.num_regions_vlm ?? 'n/a'}}</div>
              </div>
              <div class="box">
                <h4>OpenWorldSAM prompts</h4>
                ${{selHtml}}
                ${{statsHtml}}
                ${{pmHtml}}
              </div>
            </div>
          </article>
        `;
      }}).join('');
    }}

    async function load() {{
      const res = await fetch('./results.json?v=' + Date.now());
      if (!res.ok) throw new Error('Failed loading results.json');
      state.payload = await res.json();
      state.rows = Array.isArray(state.payload.samples) ? state.payload.samples : [];
      renderCards();
      renderRows();
      [el.id, el.sort, el.min, el.max, el.n, el.inv].forEach(n => n.addEventListener('input', renderRows));
      el.sort.addEventListener('change', renderRows);
    }}

    load().catch((err) => {{
      el.grid.innerHTML = `<div class="empty">Failed to load report: ${{String(err.message || err)}}</div>`;
      el.count.textContent = 'Load failed';
    }});
  </script>
</body>
</html>
"""


def _insert_home_link(site_root: Path, page_slug: str, title: str) -> None:
    index_path = site_root / "index.html"
    if not index_path.exists():
        return
    html = index_path.read_text(encoding="utf-8")
    btn = f'<a class="btn" href="./{page_slug}/index.html">{title}</a>'
    if btn in html:
        return
    marker = "</p>"
    pos = html.find(marker)
    if pos == -1:
        html += f"\n<p>{btn}</p>\n"
    else:
        html = html[:pos] + "      " + btn + "\n      " + html[pos:]
    index_path.write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    page_slug = args.page_slug or f"texow_sam_{args.run_id}"
    run_paths = _load_run_paths(cfg=cfg, run_id=args.run_id, csv_name=args.csv_name)

    rwtd_root = Path(cfg["paths"]["rwtd_root"]).expanduser()
    rwtd_ds = RWTDDataset(
        root=rwtd_root,
        images_dir=str(cfg["rwtd"]["images_dir"]),
        masks_dir=str(cfg["rwtd"]["masks_dir"]),
        image_exts=cfg["rwtd"]["image_exts"],
        require_masks=True,
    )

    summary = _read_json(run_paths.eval_summary)
    metric_rows = _read_csv_rows(run_paths.metrics_csv)
    image_ids = {str(r.get("image_id", "")).strip() for r in metric_rows if str(r.get("image_id", "")).strip()}

    site_root = args.site_root.expanduser()
    page_root = site_root / page_slug
    if page_root.exists():
        shutil.rmtree(page_root)
    page_root.mkdir(parents=True, exist_ok=True)

    # Copy metrics and metadata
    (page_root / "metrics").mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_paths.metrics_csv, page_root / "metrics" / "rwtd_metrics.csv")
    shutil.copy2(run_paths.eval_summary, page_root / "eval_summary.json")
    run_summary = run_paths.run_root / "run_summary.json"
    if run_summary.exists():
        shutil.copy2(run_summary, page_root / "run_summary.json")

    _copy_assets_to_page(
        page_root=page_root,
        run_paths=run_paths,
        rwtd_ds=rwtd_ds,
        image_ids=image_ids,
    )

    payload = _build_results_payload(
        run_id=args.run_id,
        title=args.title,
        method=args.method,
        texturesam_nonagg=float(args.texturesam_nonagg),
        texturesam_agg=float(args.texturesam_agg),
        summary=summary,
        metric_rows=metric_rows,
        page_root=page_root,
    )
    _write_json(page_root / "results.json", payload)
    (page_root / "index.html").write_text(_build_index_html(args.title), encoding="utf-8")

    # Update home page with a quick link.
    _insert_home_link(site_root=site_root, page_slug=page_slug, title=f"Open {args.title}")

    print(f"Published: {page_root}")
    print(f"Rows: {len(payload.get('samples', []))}")
    print(f"Home index updated: {site_root / 'index.html'}")


if __name__ == "__main__":
    main()
