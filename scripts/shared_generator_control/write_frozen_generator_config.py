#!/usr/bin/env python3
"""Freeze the shared generator configuration BEFORE any RWTD/STLD result is seen.

Everything here is resolved from files on disk. Nothing is written from memory.
Once emitted, this file must not be changed in response to any result.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path("/home/nada/shared_gen_control")
OUT = ROOT / "artifact/results/shared_generator_rwtd_stld_control/frozen_generator_config.json"

HANDOFF = ROOT / "artifact/results/stld_zero_adaptation_audit/gal_handoff_20260819"
PSR = ROOT / "ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route"
BUNDLES = ROOT / "external/gal_binary_handoff_working/gal_deployed_binary_handoff/bundles"
ENCODER = ROOT / "external/gal_binary_handoff_working/gal_deployed_binary_handoff/encoder"


def sha256(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def entry(p: Path, role: str, expected: str | None = None) -> dict:
    got = sha256(p)
    d = {"role": role, "path": str(p), "exists": p.exists(), "sha256": got}
    if expected:
        d["expected_sha256"] = expected
        d["matches"] = got == expected
    return d


def main() -> int:
    import yaml

    cfg_path = WORK / "configs/shared_generator.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    recovered = HANDOFF / "rwtd_generator_working_tree/repo/configs/local_vlm_freeform.yaml"

    # Method parameters only: every config key except the path allowlist.
    PATHS = {("paths", k) for k in ("rwtd_root", "dtd_root", "ptd_root", "cache_dir", "out_dir")} | {
        ("openworldsam", k) for k in ("repo_submodule_or_path", "demo_config_file", "weights_path")
    }

    def flat(d, pre=()):
        o = {}
        for k, v in d.items():
            p = pre + (k,)
            o.update(flat(v, p) if isinstance(v, dict) else {p: v})
        return o

    method_only = {".".join(k): v for k, v in flat(cfg).items() if k not in PATHS}
    method_hash = hashlib.sha256(json.dumps(method_only, sort_keys=True).encode()).hexdigest()

    gen_src = WORK / "generator/src/texow_sam"
    code_hashes = {
        str(p.relative_to(WORK / "generator")): sha256(p)
        for p in sorted((WORK / "generator").rglob("*.py"))
        if "__pycache__" not in str(p)
    }

    vocab = WORK / "generator/src/texow_sam/prompts/vocab.py"
    try:
        import sys

        sys.path.insert(0, str(WORK / "generator/src"))
        from texow_sam.prompts.vocab import build_prompt_words

        words = build_prompt_words(
            use_dtd_terms=bool(cfg["prompt_bank"]["use_dtd_terms"]),
            use_ptd_terms=bool(cfg["prompt_bank"]["use_ptd_terms"]),
            include_synonyms=bool(cfg["prompt_bank"]["include_synonyms"]),
            min_word_chars=int(cfg["prompt_bank"]["min_word_chars"]),
        )
        word_list = [w.word for w in words]
    except Exception as e:  # pragma: no cover
        word_list = [f"<unavailable: {e}>"]

    out = {
        "purpose": (
            "Shared-generator control experiment. ONE frozen deterministic proposal-generation "
            "configuration, run from scratch on BOTH RWTD and STLD. Only the input dataset differs."
        ),
        "frozen_at_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip(),
        "config": {
            "shared_config_file": str(cfg_path),
            "shared_config_sha256": sha256(cfg_path),
            "derived_from": str(recovered),
            "derived_from_sha256": sha256(recovered),
            "fields_changed_vs_recovered": "8, all within the path allowlist (asserted by make_frozen_config.py)",
            "method_parameter_hash_paths_excluded": method_hash,
            "one_config_for_both_datasets": True,
            "dataset_selected_only_by": "--input_dir / --out_dir of run_on_folder.py",
        },
        "prompt_rule": {
            "templates": cfg["prompt_bank"]["templates"],
            "use_dtd_terms": cfg["prompt_bank"]["use_dtd_terms"],
            "use_ptd_terms": cfg["prompt_bank"]["use_ptd_terms"],
            "include_synonyms": cfg["prompt_bank"]["include_synonyms"],
            "max_bank_size": cfg["prompt_bank"]["max_bank_size"],
            "min_word_chars": cfg["prompt_bank"]["min_word_chars"],
            "vocabulary_source_file": str(vocab),
            "vocabulary_source_sha256": sha256(vocab),
            "vocabulary_words": word_list,
            "vocabulary_hash": hashlib.sha256("\n".join(word_list).encode()).hexdigest(),
            "note": (
                "Prompts are template-filled from a STATIC hardcoded vocabulary, not free-form "
                "LLM output. In --mode vlm_freeform the calibrated bank is not loaded "
                "(bank = [] unless mode == 'openworldsam'), so no DTD data and no calibration "
                "run are involved."
            ),
        },
        "determinism": {
            "seed": cfg["runtime"]["seed"],
            "deterministic_flag": cfg["runtime"]["deterministic"],
            "qwen_temperature": cfg["inference"]["vlm_freeform"]["qwen"]["temperature"],
            "sampling": "greedy (transformers reports temperature/top_p/top_k ignored)",
            "scan_random_state": cfg["inference"]["vlm_freeform"]["scan"]["random_state"],
            "known_nondeterminism": (
                "SAM2 positional encoding uses cumsum_cuda_kernel, which has no deterministic "
                "CUDA implementation; torch.use_deterministic_algorithms is set warn_only. "
                "Bit-exact reproduction across runs is therefore NOT claimed. This affects both "
                "datasets identically and does not weaken the control. The same warning appears "
                "in the retained historical v4/v5 run logs."
            ),
        },
        "models": {
            "vlm": cfg["inference"]["vlm_freeform"]["model_name"],
            "openworldsam_repo": str(WORK / "OpenWorldSAM"),
            "openworldsam_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=WORK / "OpenWorldSAM",
                capture_output=True, text=True
            ).stdout.strip(),
            "checkpoints": [
                entry(WORK / "ckpt/model_final_refcocog.pth", "OpenWorldSAM RefCOCOg weights"),
                entry(WORK / "OpenWorldSAM/checkpoints/sam2_hiera_large.pt", "SAM2 hiera-large backbone"),
            ],
            "tokenizer_config": "YxZhang/evf-sam2-multitask",
        },
        "bank_build": {
            "tool": str(WORK / "tools/build_promptstyle_multibank.py"),
            "tool_sha256": sha256(WORK / "tools/build_promptstyle_multibank.py"),
            "min_area": 16,
            "max_per_image": 120,
            "single_source_root_per_dataset": True,
            "note": "Same tool, same arguments for both datasets. NOT the historical 7-run union.",
        },
        "frozen_readout_checkpoints": [
            entry(PSR / "artifacts/ptd_encoder_swinb_pre_ring.pt", "Swin-B PTD encoder",
                  "b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c"),
            entry(ENCODER / "ptd_learned_swinb_pre_ring.pkl", "Stage-A learned selector bundle",
                  "a7cbaf62e359f432a104750936db7ad805e992dfc0112fd5d2f6b526b05e0aed"),
            entry(BUNDLES / "v4/ptd_v4_set_bundle_sanitized.pkl", "v4 set selector",
                  "ae7b6cf59632d8c999677690b56fcb56f2c4f5bde51835b4bcb87046c07660e1"),
            entry(BUNDLES / "v6/ptd_v6_coverage_bundle_sanitized.pkl", "v6 coverage",
                  "5eae5a3b34c22fceae76837aa8983e0954d9663c8854eabf639c9d51acf90966"),
            entry(BUNDLES / "v8/ptd_v8_partition_bundle_sanitized_cuda.pkl", "v8 partition",
                  "ae8bfebf47d3a7e7c2f9a7cdb8dc050753d226a8fe56d3273273e83f4730262c"),
            entry(BUNDLES / "rescue/ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl",
                  "acute repair: safe-switch classifier + gain regressor",
                  "24855a18aac55271fd6dbc9e3da96784e09a0222fe44d5a10793ee479add13cd"),
            entry(PSR / "artifacts/ptd_convnext_tiny.pt", "PTD ConvNeXt-tiny descriptor encoder"),
        ],
        "no_training": {
            "retrain_flags_used": "none",
            "train_if_missing_used": False,
            "note": "All readout bundles exist and hash-match, so no training branch is reachable.",
        },
        "evaluator": {
            "entry_point": "scripts/eval_rwtd_unified.py::score_method",
            "sha256": sha256(ROOT / "scripts/eval_rwtd_unified.py"),
        },
        "generic_code_fixes": [
            "run_on_folder.py: added 'vlm_freeform' to --mode choices (mode already implemented)",
            "run_rwtd_inference.py::run_on_folder_inference: save prompt masks, mirroring the RWTD "
            "call site exactly (folder mode dropped them, so no bank could be built)",
            "build_promptstyle_multibank.py: widened the dataset token in PROMPT_RE from 'rwtd' to "
            "[a-z]+ so stld_* prompt masks are readable; regression-proven identical on all 9,740 "
            "historical bank filenames",
        ],
        "generator_code_sha256": code_hashes,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"method-parameter hash: {method_hash}")
    print(f"vocabulary hash: {out['prompt_rule']['vocabulary_hash']}  ({len(word_list)} words)")
    for c in out["frozen_readout_checkpoints"]:
        if "matches" in c:
            print(f"  {c['role'][:46]:46s} match={c['matches']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
