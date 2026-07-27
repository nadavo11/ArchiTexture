"""V4 Priority 2 — paired bootstrap 95% CIs + paired effect sizes.

Two families, each fully paired on identical image IDs, per-image values preserved:

(A) Feature Table-1 controls on fixed-253 (feature-probe permutation-invariant
    mIoU/ARI). Reference = SAM2.1-small; every other frozen source is compared
    against it on the same 253 crop_names.
(B) Proposal-route oracle gaps on RWTD full-256 (official evaluator, from the
    retained oracle per-image CSV): deployed final vs Stage-A core (repair gain),
    final vs best-single-proposal oracle, and final vs bank upper bound.

Outputs machine-readable JSON + CSV under outputs/rebuttal/v4_stats/.
Deterministic: fixed bootstrap seed. No variance is synthesized.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rebuttal/v4_stats"
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = 10000
SEED = 0


def paired_bootstrap(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    """Bootstrap the paired difference (a - b) over shared indices."""
    assert a.shape == b.shape
    d = a - b
    n = len(d)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot = d[idx].mean(axis=1)
    # Cohen's dz (paired) + rank-biserial (paired, sign-based) effect sizes
    dz = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else 0.0
    n_pos = int((d > 0).sum()); n_neg = int((d < 0).sum())
    rank_biserial = (n_pos - n_neg) / n if n else 0.0
    return {
        "n": n,
        "mean_a": float(a.mean()), "mean_b": float(b.mean()),
        "mean_diff": float(d.mean()),
        "diff_ci95_low": float(np.quantile(boot, 0.025)),
        "diff_ci95_high": float(np.quantile(boot, 0.975)),
        "diff_significant_at_95": bool(np.quantile(boot, 0.025) > 0 or np.quantile(boot, 0.975) < 0),
        "cohens_dz": dz,
        "rank_biserial": float(rank_biserial),
        "n_pos": n_pos, "n_neg": n_neg, "n_tie": int((d == 0).sum()),
    }


def load_feature_csv(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with path.open() as fh:
        for row in csv.DictReader(fh):
            out[row["crop_name"]] = {"miou": float(row["miou"]), "ari": float(row["ari"])}
    return out


def family_a() -> dict:
    base = ROOT / "outputs/rebuttal"
    sources = {
        "sam2.1-small": base / "feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
        "dinov3": base / "feature_probe_controls_rwtd_fixed253_dinov3/per_sample_metrics.csv",
        "sam2.1-large": base / "feature_probe_controls_rwtd_fixed253_addamodel/per_sample_metrics.csv",
        "mask2former": base / "feature_probe_controls_rwtd_fixed253_mask2former/per_sample_metrics.csv",
        "dinov2": base / "feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
        "clip": base / "feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
        "rgb-lab-gabor": base / "feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
        "random": base / "feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv",
    }
    # the 5-source CSV holds dinov2/clip/rgb/random/sam-small together; filter by source col
    def load_multi(path: Path) -> dict[str, dict[str, dict[str, float]]]:
        d: dict[str, dict[str, dict[str, float]]] = {}
        with path.open() as fh:
            for row in csv.DictReader(fh):
                d.setdefault(row["source"], {})[row["crop_name"]] = {
                    "miou": float(row["miou"]), "ari": float(row["ari"])}
        return d
    multi = load_multi(base / "feature_probe_controls_rwtd_fixed253/per_sample_metrics.csv")
    tables = {
        "sam2.1-small": multi["sam2.1-small"],
        "dinov2": multi["dinov2"], "clip": multi["clip"],
        "rgb-lab-gabor": multi["rgb-lab-gabor"], "random": multi["random"],
        "dinov3": load_feature_csv(sources["dinov3"]),
        "sam2.1-large": load_feature_csv(sources["sam2.1-large"]),
        "mask2former": load_feature_csv(sources["mask2former"]),
    }
    ref = tables["sam2.1-small"]
    ids = sorted(ref, key=lambda x: (len(x), x))
    rng = np.random.default_rng(SEED)
    results = {}
    for name, tab in tables.items():
        if name == "sam2.1-small":
            continue
        common = [i for i in ids if i in tab]
        a = np.array([ref[i]["miou"] for i in common]); b = np.array([tab[i]["miou"] for i in common])
        a2 = np.array([ref[i]["ari"] for i in common]); b2 = np.array([tab[i]["ari"] for i in common])
        results[f"sam2.1-small_vs_{name}"] = {
            "metric_miou": paired_bootstrap(a, b, np.random.default_rng(SEED)),
            "metric_ari": paired_bootstrap(a2, b2, np.random.default_rng(SEED)),
        }
    return {"reference": "sam2.1-small", "n_ids": len(ids), "comparisons": results}


def family_b() -> dict:
    csv_path = (ROOT / "outputs/rebuttal/proposal_bank_recoverability/"
                "oracles_rwtd_full256/rwtd_proposal_oracles_per_image.csv")
    rows = list(csv.DictReader(csv_path.open()))
    def col(name): return np.array([float(r[name]) for r in rows])
    final_iou, final_ari = col("final_iou"), col("final_ari")
    core_iou, core_ari = col("core_iou"), col("core_ari")
    single_iou, single_ari = col("single_iou"), col("single_ari")
    upper_iou, upper_ari = col("upper_iou"), col("upper_ari")
    comps = {
        "final_vs_core_iou": paired_bootstrap(final_iou, core_iou, np.random.default_rng(SEED)),
        "final_vs_core_ari": paired_bootstrap(final_ari, core_ari, np.random.default_rng(SEED)),
        "upper_vs_final_iou": paired_bootstrap(upper_iou, final_iou, np.random.default_rng(SEED)),
        "upper_vs_final_ari": paired_bootstrap(upper_ari, final_ari, np.random.default_rng(SEED)),
        "single_oracle_vs_final_iou": paired_bootstrap(single_iou, final_iou, np.random.default_rng(SEED)),
        "single_oracle_vs_final_ari": paired_bootstrap(single_ari, final_ari, np.random.default_rng(SEED)),
    }
    return {"n_images": len(rows), "evaluator": "official no-agg (retained oracle per-image csv)",
            "comparisons": comps}


def main() -> int:
    result = {
        "n_boot": N_BOOT, "seed": SEED,
        "family_A_feature_table1_fixed253": family_a(),
        "family_B_proposal_oracle_gaps_full256": family_b(),
    }
    (OUT / "paired_stats.json").write_text(json.dumps(result, indent=2) + "\n")

    # flat CSV
    flat = []
    for comp, m in result["family_A_feature_table1_fixed253"]["comparisons"].items():
        for metric in ("miou", "ari"):
            s = m[f"metric_{metric}"]
            flat.append({"family": "A_feature", "comparison": comp, "metric": metric, **s})
    for comp, s in result["family_B_proposal_oracle_gaps_full256"]["comparisons"].items():
        flat.append({"family": "B_proposal", "comparison": comp, "metric": comp.split("_")[-1], **s})
    with (OUT / "paired_stats.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0]))
        w.writeheader(); w.writerows(flat)
    for r in flat:
        star = "*" if r.get("diff_significant_at_95") else " "
        print(f"{star} {r['family']:10s} {r['comparison']:34s} {r['metric']:4s} "
              f"diff={r['mean_diff']:+.4f} [{r['diff_ci95_low']:+.4f},{r['diff_ci95_high']:+.4f}] dz={r['cohens_dz']:+.2f}")
    print("WROTE", OUT / "paired_stats.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
