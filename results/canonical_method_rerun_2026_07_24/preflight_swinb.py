#!/usr/bin/env python3
"""Strict preflight for the historical Swin-B encoder under isolated timm 0.6.13.

Fails loudly (SystemExit != 0) on ANY deviation: missing/extra/shape-mismatched
keys, non-strict load, wrong output dim, or non-deterministic features. No key
rewriting, adapters, reshaping, or fallback.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np

REPO = Path("/home/nada/PycharmProjects/ArchiTexture")
ROUTE = REPO / "ArchiTexture_NeurIPS_ED_submission_20260502" / "proposal-space-route"
sys.path.insert(0, str(ROUTE))
CKPT = ROUTE / "artifacts/ptd_encoder_swinb_pre_ring.pt"
OUT = REPO / "results/canonical_method_rerun_2026_07_24/artifacts/preflight_swinb.json"

import torch  # noqa: E402
import timm  # noqa: E402
from proposal_space_route.ptd_data import PTDImageBackend  # noqa: E402
from proposal_space_route.ptd_encoder import PTDEncoderConfig, PTDTextureEncoder  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fail(msg: str, rec: dict) -> None:
    rec["PASSED"] = False
    rec["failure"] = msg
    OUT.write_text(json.dumps(rec, indent=2) + "\n")
    print("PREFLIGHT FAILED:", msg)
    raise SystemExit(2)


def main() -> int:
    rec: dict = {"checkpoint": str(CKPT), "timm": timm.__version__,
                 "timm_path": timm.__file__, "torch": torch.__version__}
    assert timm.__version__ == "0.6.13", f"expected timm 0.6.13, got {timm.__version__}"
    rec["checkpoint_sha256"] = sha256(CKPT)

    # --- strict key comparison against a fresh timm 0.6.13 backbone ---
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
    bk = {k[len("backbone."):]: tuple(v.shape) for k, v in ck.items() if k.startswith("backbone.")}
    base = timm.create_model("swin_base_patch4_window7_224", pretrained=False, num_classes=0)
    msd = {k: tuple(v.shape) for k, v in base.state_dict().items()}
    missing = [k for k in bk if k not in msd]
    extra = [k for k in msd if k not in bk and not k.startswith("head")]
    mism = [k for k in bk if k in msd and bk[k] != msd[k]]
    rec.update(backbone_keys_ckpt=len(bk), backbone_keys_model=len(msd),
               missing_keys=len(missing), unexpected_keys=len(extra), shape_mismatches=len(mism))
    if missing or extra or mism:
        fail(f"key/shape mismatch: missing={missing[:3]} extra={extra[:3]} mism={mism[:3]}", rec)

    # --- historical code path loads with strict=True internally ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        enc = PTDTextureEncoder(PTDEncoderConfig(checkpoint=CKPT, device=device))
    except Exception as e:
        fail(f"PTDTextureEncoder strict load failed: {e!r}", rec)
    rec["strict_load"] = True
    rec["backbone_name"] = enc.model.backbone_name

    # --- feature sanity + determinism on five fixed PTD images ---
    backend = PTDImageBackend(REPO / "datasets/ptd/extracted")
    manifest = [ln for ln in backend.manifest_lines() if ln.strip()]
    fixed = manifest[:5]  # deterministic selection
    rec["fixed_images"] = fixed
    dims = set()
    determinism_ok = True
    for rel in fixed:
        img = backend.read_rgb(rel)
        h, w = img.shape[:2]
        mask = np.zeros((h, w), bool)
        mask[h // 4:3 * h // 4, w // 4:3 * w // 4] = True
        e1 = enc.encode_regions(img, [mask])[0]
        e2 = enc.encode_regions(img, [mask])[0]
        dims.add(int(e1.shape[0]))
        if not np.array_equal(e1, e2):
            determinism_ok = False
    rec["embedding_dims"] = sorted(dims)
    rec["deterministic"] = determinism_ok
    if dims != {512}:
        fail(f"expected 512-D embeddings, got {sorted(dims)}", rec)
    if not determinism_ok:
        fail("non-deterministic encoder outputs on fixed images", rec)

    rec["PASSED"] = True
    OUT.write_text(json.dumps(rec, indent=2) + "\n")
    print("PREFLIGHT PASSED:", json.dumps({k: rec[k] for k in
          ("checkpoint_sha256", "backbone_keys_ckpt", "missing_keys", "unexpected_keys",
           "shape_mismatches", "strict_load", "embedding_dims", "deterministic")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
