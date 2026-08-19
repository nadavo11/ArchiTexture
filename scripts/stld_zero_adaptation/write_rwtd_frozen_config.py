#!/usr/bin/env python3
"""Freeze the RWTD source of truth into a machine-readable config BEFORE STLD is scored.

Every value here is resolved from retained RWTD artifacts and code on disk -- manifests,
checkpoints, and source files -- never from memory or from manuscript prose. Anything that
could not be resolved is recorded explicitly with status "UNRECOVERABLE", because an
unresolved element is itself an admission-test result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifact/results/stld_zero_adaptation_audit/rwtd_frozen_config.json"

PSR = ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route"
UPSTREAM = ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502/TextureSAM_upstream_20260303"
HANDOFF = ROOT / "external/gal_binary_handoff_working/gal_deployed_binary_handoff"
FC = ROOT / "scripts/feature_clustering"


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entry(path: Path, role: str, expected: str | None = None) -> dict:
    got = sha256(path)
    d = {
        "role": role,
        "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "exists": path.exists(),
        "sha256": got,
    }
    if expected is not None:
        d["expected_sha256"] = expected
        d["hash_matches_release_manifest"] = (got == expected)
    return d


def main() -> int:
    cfg = {
        "purpose": (
            "Frozen RWTD source of truth, resolved from retained artifacts, recorded before "
            "any STLD evaluation. Used to decide whether STLD can be run with zero adaptation."
        ),
        "rwtd_official_package": "artifact/results/official_rwtd_unified",
        "rwtd_package_commit": "6ac5c03255e6adb83e5cf2360204ff09b0bfea7b",
        "rwtd_population": {"n_images": 253, "n_gt_regions": 506,
                            "manifest": "artifact/results/official_rwtd_unified/rwtd_253_manifest.txt"},

        "evaluator": {
            "entry_point": "scripts/eval_rwtd_unified.py::score_method",
            "released_metric_implementation":
                "eval_no_agg_masks.calculate_metrics_per_gt (called unmodified)",
            "files": [
                entry(ROOT / "scripts/eval_rwtd_unified.py", "unified scorer"),
                entry(UPSTREAM / "eval_no_agg_masks.py", "released metric implementation"),
            ],
            "eligibility_rule": "predicted mask scored against a region iff overlap >= 1 pixel",
            "partition_serialization": "saved mask + its exact complement over the full image domain",
            "missing_output_policy": "region with no eligible prediction contributes 0 (fixed denominator)",
            "aggregation": "unweighted mean over all annotated regions",
            "gt_inside_scorer": False,
        },

        "frozen_feature_diagnostic": {
            "grid": [64, 64],
            "seed": 0,
            "metric": "cosine",
            "clustering": "deterministic k=2, farthest-point init, 25 iterations, tol 1e-4, no restarts",
            "upsampling": "upsample_label_map_to_image to native image size",
            "empty_cluster_handling": "probe raises unless exactly 2 clusters are present",
            "flip_handling": "none in this probe path",
            "representations": [
                "sam2.1-small", "dinov3", "sam2.1-large", "mask2former",
                "dinov2", "clip", "rgb-lab-gabor", "random",
            ],
            "files": [
                entry(FC / "control_feature_probe.py", "FrozenSource: extraction/pooling/normalization"),
                entry(FC / "run_fixed253_feature_controls.py", "ExtendedSource, GRID/SEED/METRIC"),
                entry(FC / "src/rwtd_sam3/models/sam3_coarse_vs_fine_scale_probe.py",
                      "k-means + upsample + partition readout"),
                entry(ROOT / "scripts/export_feature_probe_masks.py", "RWTD mask export driver"),
            ],
            "provenance_note": (
                "control_feature_probe.py is NOT tracked in git at any commit; it exists only as an "
                "untracked working-tree file. Vendored into this branch so the STLD run is reproducible."
            ),
        },

        "proposal_route": {
            "core_readout_checkpoints": [
                entry(PSR / "artifacts/ptd_encoder_swinb_pre_ring.pt", "Swin-B PTD encoder",
                      "b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c"),
                entry(HANDOFF / "encoder/ptd_learned_swinb_pre_ring.pkl", "Stage-A learned selector bundle",
                      "a7cbaf62e359f432a104750936db7ad805e992dfc0112fd5d2f6b526b05e0aed"),
                entry(HANDOFF / "bundles/rescue/ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl",
                      "acute repair bundle: safe-switch classifier + gain regressor",
                      "24855a18aac55271fd6dbc9e3da96784e09a0222fe44d5a10793ee479add13cd"),
            ],
            "proposal_generation": {
                "status": "UNRECOVERABLE",
                "what_the_rwtd_bank_actually_is": (
                    "A 9,740-mask prompt-style multibank formed by unioning FIVE heterogeneous "
                    "VLM/OpenWorldSAM referring-segmentation runs, not SAM automatic mask generation."
                ),
                "source_runs": {
                    "ow_calibrated_dtd_run1": 1533,
                    "vlm_freeform_rwtd_v2": 524,
                    "vlm_freeform_rwtd_v3_scan": 505,
                    "vlm_freeform_rwtd_v4_qwen3": 554,
                    "vlm_freeform_rwtd_v5_qwen3_multiscale_attr": 6624,
                },
                "external_origin": [
                    "/home/galoren/TextureSAM-v2 (not a git repo; exact commit status NEVER FOUND)",
                    "/home/galoren/repo/outputs/rwtd_runs/* (generation outputs, not retained)",
                ],
                "generator_code_present_in_repo": False,
                "generator_code_present_in_handoff": False,
                "blocking_reason": (
                    "The proposal-generation chain (VLM free-form prompt synthesis with Qwen3 + "
                    "EVF-SAM2/OpenWorldSAM referring segmentation) cannot be re-run on any new "
                    "dataset: its code was never captured, its source repo has no git provenance, "
                    "and its prompts were LLM-generated per image."
                ),
            },
            "stld_assets_in_handoff": {
                "status": "NONE",
                "evidence": "grep -ri stld over the deployed binary handoff returns zero matches",
            },
        },

        "raw_sam_baseline": {
            "rwtd_masks": "ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/"
                          "experiments/sam2_original_baselines_20260313/rwtd/masks",
            "stld_masks": "ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/"
                          "experiments/sam2_original_baselines_20260313/stld/masks",
            "note": "Both datasets were produced in the same dated generation batch with the "
                    "same manifest schema, so this row is comparable across datasets.",
        },

        "comparator_textureSAM": {
            "rwtd_masks": "ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/"
                          "reports/repro_upstream_eval/official_0p3_masks",
            "stld_status": "UNAVAILABLE",
            "reason": "No TextureSAM STLD prediction bank is retained, and the repo records that "
                      "regenerating it would require running the TextureSAM STLD inference "
                      "pipeline, which is not present.",
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    for c in cfg["proposal_route"]["core_readout_checkpoints"]:
        print(f"  {c['role']:52s} match={c.get('hash_matches_release_manifest')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
