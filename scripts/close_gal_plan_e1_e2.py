#!/usr/bin/env python3
"""Close Gal-plan E1 and the executable, no-learning portion of E2.

This script is intentionally evaluation-only.  It validates the exact recovered
proposal-bank bytes, uses the frozen common-253 membership, never reads RWTD labels
until all ranking/selection decisions are fixed, and writes only scalar results.

The preserved proposal-bank ``mNNN`` index is the immutable area rank produced by
the retained bank builder.  The script verifies, for every image, that ranks are
unique/contiguous and mask areas are non-increasing before using that order.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_rwtd_generic_bank_baselines import (  # noqa: E402
    _agglomerative_partition,
    _centrality,
    _medoid_single,
    _pairwise_cosine,
    _spectral_partition,
)
from scripts.build_rwtd_proposal_oracles import _compatible_components, _select_best  # noqa: E402
from texturesam_v2.features import compute_texture_feature_map, region_descriptor, region_variance  # noqa: E402
from texturesam_v2.io_utils import (  # noqa: E402
    ensure_binary,
    ensure_binary_gt,
    infer_rwtd_dirs,
    read_image_rgb,
    read_mask_raw,
)
from texturesam_v2.metrics import rwtd_invariant_metrics  # noqa: E402


BANK_DIGEST = "bbee5007889dd274855a63be33c52a561cbae9152e4e766750458acd0530224c"
MASK_RE = re.compile(r"^rwtd_(?P<image_id>\d+)_p(?P<source>\d+)_m(?P<rank>\d+)\.png$")
TOP_K = (1, 3, 5, 10)
MIN_AREA = 24


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--handoff-root", type=Path, required=True)
    p.add_argument("--rwtd-root", type=Path, required=True)
    p.add_argument(
        "--matched-membership",
        type=Path,
        default=ROOT / "outputs/rebuttal/feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
    )
    p.add_argument("--results-root", type=Path, default=ROOT / "artifact/results")
    p.add_argument("--figures-root", type=Path, default=ROOT / "artifact/figures")
    return p.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_bank(handoff_root: Path) -> tuple[dict[int, list[Path]], dict[str, object]]:
    bank_root = handoff_root / "proposal_bank/payload"
    manifest_path = handoff_root / "proposal_bank/PROPOSAL_BANK_MANIFEST.tsv"
    expected: dict[str, str] = {}
    with manifest_path.open(encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) != 2:
                raise RuntimeError(f"Malformed proposal manifest row: {row!r}")
            expected[row[0]] = row[1]

    observed_names = {p.name for p in bank_root.glob("*.png")}
    if observed_names != set(expected):
        missing = sorted(set(expected) - observed_names)
        extra = sorted(observed_names - set(expected))
        raise RuntimeError(f"Proposal-bank membership mismatch; missing={missing[:5]} extra={extra[:5]}")

    manifest_lines: list[str] = []
    by_image: dict[int, list[tuple[int, Path, int]]] = defaultdict(list)
    for name in sorted(expected):
        path = bank_root / name
        observed = sha256(path)
        if observed != expected[name]:
            raise RuntimeError(f"Proposal hash mismatch: {name}: {observed} != {expected[name]}")
        manifest_lines.append(f"{name}\t{observed}\n")
        match = MASK_RE.fullmatch(name)
        if match is None:
            raise RuntimeError(f"Unexpected proposal filename: {name}")
        mask = ensure_binary(read_mask_raw(path))
        by_image[int(match.group("image_id"))].append((int(match.group("rank")), path, int(mask.sum())))

    digest = hashlib.sha256("".join(manifest_lines).encode()).hexdigest()
    if digest != BANK_DIGEST:
        raise RuntimeError(f"Proposal content-manifest digest mismatch: {digest} != {BANK_DIGEST}")
    if len(expected) != 9740 or len(by_image) != 256:
        raise RuntimeError(f"Unexpected proposal-bank dimensions: entries={len(expected)} images={len(by_image)}")

    ranked: dict[int, list[Path]] = {}
    for image_id, entries in by_image.items():
        entries.sort(key=lambda x: x[0])
        ranks = [x[0] for x in entries]
        areas = [x[2] for x in entries]
        if ranks != list(range(len(entries))):
            raise RuntimeError(f"Non-contiguous preserved proposal ranking for RWTD {image_id}")
        if any(a < b for a, b in zip(areas, areas[1:], strict=False)):
            raise RuntimeError(f"Preserved proposal ranking is not non-increasing by area for RWTD {image_id}")
        ranked[image_id] = [x[1] for x in entries]

    return ranked, {
        "manifest": str(manifest_path.resolve()),
        "content_manifest_sha256": digest,
        "entry_count": len(expected),
        "image_count": len(by_image),
        "rank_semantics": "immutable non-increasing mask area; ties retain bank-builder source/name order",
        "rank_validation": "PASS for 256/256 images",
    }


def matched_ids(path: Path) -> list[int]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = sorted({int(r["crop_name"]) for r in rows if r["source"] == "sam2.1-small"})
    if len(ids) != 253:
        raise RuntimeError(f"Expected fixed matched-253 membership, observed {len(ids)} IDs")
    return ids


def load_masks(paths: list[Path], shape: tuple[int, int]) -> list[np.ndarray]:
    masks: list[np.ndarray] = []
    for path in paths:
        mask = ensure_binary(read_mask_raw(path))
        if mask.shape != shape:
            raise RuntimeError(f"Shape mismatch for {path}: {mask.shape} != {shape}")
        if int(mask.sum()) >= MIN_AREA:
            masks.append(mask.astype(np.uint8))
    return masks


def union(masks: list[np.ndarray]) -> np.ndarray:
    out = np.zeros_like(masks[0], dtype=np.uint8)
    for mask in masks:
        out |= mask.astype(np.uint8)
    return out


def homogeneity_pick(feature_map: np.ndarray, proposals: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    """Minimize area-weighted within-region variance for mask and complement.

    This is the predeclared, label-free two-region texture-homogeneity objective.
    No coefficients or thresholds are selected on RWTD.
    """
    best_index = 0
    best_score = float("inf")
    for index, mask in enumerate(proposals):
        area = float(mask.mean())
        score = area * region_variance(feature_map, mask) + (1.0 - area) * region_variance(feature_map, 1 - mask)
        if score < best_score:
            best_index, best_score = index, score
    return proposals[best_index], [best_index]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]], method_key: str = "candidate_family") -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(str(row[method_key]), str(row.get("k", "")))].append(row)
    out: list[dict[str, object]] = []
    for (method, k), values in groups.items():
        miou = np.asarray([float(x["miou"]) for x in values])
        ari = np.asarray([float(x["ari"]) for x in values])
        out.append({
            "method": method,
            "k": k,
            "population": "RWTD fixed matched-253",
            "evaluator": "Family A partition-invariant per-image",
            "n": len(values),
            "mean_miou": float(miou.mean()),
            "mean_ari": float(ari.mean()),
            "fraction_miou_ge_0.5": float((miou >= 0.5).mean()),
            "fraction_miou_ge_0.7": float((miou >= 0.7).mean()),
            "fraction_miou_ge_0.9": float((miou >= 0.9).mean()),
        })
    return out


def main() -> int:
    args = parse_args()
    ranked_paths, bank_validation = validate_bank(args.handoff_root)
    ids = matched_ids(args.matched_membership)
    image_dir, label_dir = infer_rwtd_dirs(args.rwtd_root)
    image_paths = {
        int(path.stem): path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    }
    missing = [i for i in ids if i not in ranked_paths or i not in image_paths or not (label_dir / f"{i}.png").exists()]
    if missing:
        raise RuntimeError(f"Matched-population assets missing for IDs: {missing}")

    e1_rows: list[dict[str, object]] = []
    e2_rows: list[dict[str, object]] = []
    for position, image_id in enumerate(ids, start=1):
        image = read_image_rgb(image_paths[image_id])
        gt = ensure_binary_gt(read_mask_raw(label_dir / f"{image_id}.png"), strict=False)
        ranked_proposals = load_masks(ranked_paths[image_id], gt.shape)
        # The retained generic-baseline implementation consumes the bank in
        # lexicographic filename order. Preserve that order for exact baseline
        # tie-breaking while using the separately verified area rank for E1.
        generic_proposals = load_masks(sorted(ranked_paths[image_id], key=lambda p: p.name), gt.shape)
        if len(ranked_proposals) < max(TOP_K):
            raise RuntimeError(f"RWTD {image_id} has only {len(ranked_proposals)} valid proposals")

        feature_map = compute_texture_feature_map(image)
        descriptors = [region_descriptor(feature_map, mask) for mask in generic_proposals]
        similarity = _pairwise_cosine(descriptors)
        centrality = _centrality(similarity)

        single = _select_best(ranked_proposals, gt)
        components = _compatible_components(image, ranked_proposals, MIN_AREA)
        component = _select_best(components, gt)

        topk_picks = {k: _select_best(ranked_proposals[:k], gt) for k in TOP_K}
        prefix_unions = [union(ranked_proposals[:k]) for k in TOP_K]
        finite_family = _select_best(ranked_proposals + components + prefix_unions, gt)

        families = [
            ("best_single_proposal", "", single),
            ("connected_component_merge_oracle", "", component),
            ("prescribed_finite_family_upper", "", finite_family),
        ] + [("rank_top_k_best_proposal", str(k), topk_picks[k]) for k in TOP_K]
        for family, k, pick in families:
            e1_rows.append({
                "image_id": image_id,
                "population": "RWTD fixed matched-253",
                "evaluator": "Family A partition-invariant per-image",
                "candidate_family": family,
                "k": k,
                "candidate_count": pick.candidate_count,
                "selected_index": pick.candidate_index,
                "miou": float(pick.metrics.iou),
                "ari": float(pick.metrics.ari),
            })

        largest = ranked_proposals[0]
        medoid, medoid_group = _medoid_single(generic_proposals, similarity, centrality)
        homogeneity, homogeneity_group = homogeneity_pick(feature_map, generic_proposals)
        spectral, spectral_group = _spectral_partition(generic_proposals, similarity, centrality)
        agglomerative, agglomerative_group = _agglomerative_partition(generic_proposals, similarity, centrality)
        for method, pred, selected in (
            ("largest_mask_coverage", largest, [0]),
            ("medoid_proposal", medoid, medoid_group),
            ("texture_homogeneity", homogeneity, homogeneity_group),
            ("spectral_grouping", spectral, spectral_group),
            ("agglomerative_grouping", agglomerative, agglomerative_group),
        ):
            metrics = rwtd_invariant_metrics(pred, gt)
            e2_rows.append({
                "image_id": image_id,
                "population": "RWTD fixed matched-253",
                "evaluator": "Family A partition-invariant per-image",
                "method": method,
                "proposal_count": len(ranked_proposals),
                "selected_count": len(selected),
                "miou": float(metrics.iou),
                "ari": float(metrics.ari),
            })
        if position % 25 == 0 or position == len(ids):
            print(f"[gal-plan E1/E2] processed {position}/{len(ids)}", flush=True)

    e1_summary = summarize(e1_rows)
    e2_summary = summarize(
        [{**r, "candidate_family": r["method"], "k": ""} for r in e2_rows]
    )
    write_csv(args.results_root / "rwtd_galplan_e1_oracles.csv", e1_rows)
    write_csv(args.results_root / "rwtd_galplan_e2_no_learning_per_image.csv", e2_rows)
    write_csv(args.results_root / "rwtd_galplan_e2_no_learning_summary.csv", e2_summary)

    thresholds = np.linspace(0.0, 1.0, 101)
    coverage_rows: list[dict[str, object]] = []
    for summary_method in ("best_single_proposal", "connected_component_merge_oracle", "prescribed_finite_family_upper"):
        values = np.asarray([float(r["miou"]) for r in e1_rows if r["candidate_family"] == summary_method])
        for threshold in thresholds:
            coverage_rows.append({
                "candidate_family": summary_method,
                "threshold_miou": float(threshold),
                "fraction_at_or_above": float((values >= threshold).mean()),
                "count_at_or_above": int((values >= threshold).sum()),
                "n": len(values),
            })
    write_csv(args.results_root / "rwtd_galplan_e1_coverage.csv", coverage_rows)

    args.figures_root.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    labels = {
        "best_single_proposal": "Best single proposal",
        "connected_component_merge_oracle": "Best fixed-merge component",
        "prescribed_finite_family_upper": "Prescribed finite-family upper",
    }
    for method, label in labels.items():
        rows = [r for r in coverage_rows if r["candidate_family"] == method]
        ax.plot([r["threshold_miou"] for r in rows], [r["fraction_at_or_above"] for r in rows], label=label)
    ax.set(xlabel="Oracle mIoU threshold", ylabel="Fraction of fixed matched-253 images", xlim=(0, 1), ylim=(0, 1.01))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.figures_root / "rwtd_galplan_e1_coverage.pdf")
    plt.close(fig)

    payload = {
        "status": "PASS",
        "population": {"name": "RWTD fixed matched-253", "n": len(ids), "membership_source": str(args.matched_membership.resolve())},
        "evaluator": "Family A partition-invariant per-image mIoU/ARI",
        "bank_validation": bank_validation,
        "top_k_definition": "best single proposal among the first k proposals in immutable area rank; no unions",
        "top_k": list(TOP_K),
        "connected_component_definition": "fixed pre-existing MergeConfig(adjacency_dilation=3, merge_threshold=0.50, w_texture=0.65, w_boundary=0.30, w_hetero=0.20)",
        "upper_bound_definition": "GT-selected maximum over single proposals, fixed-merge components, and area-rank prefix unions at k={1,3,5,10}; a prescribed finite-family ceiling, not an arbitrary-subset or pixelwise oracle",
        "e1_summary": e1_summary,
        "e2_no_learning_summary": e2_summary,
        "no_rwtd_label_tuning": True,
    }
    (args.results_root / "rwtd_galplan_e1_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
