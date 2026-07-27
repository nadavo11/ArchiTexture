"""Canonical PTD learner training smoke + driver (Path B).
Loads the recovered Swin-B encoder and trains the pair/merge + component-score learners on
synthetically-composited PTD scenes (self-contained; no PTD proposal bank needed).

Usage:
  python train_smoke.py smoke   # tiny num_samples, validates the whole path
  python train_smoke.py full --seed 1337 --num-samples 900 --out-bundle bundles/v3_seed1337.pkl
"""
import argparse, json, sys, time
from pathlib import Path

PTD_ROOT = Path.home() / "architexture_repro/datasets/ptd/extracted"
ENC = Path.home() / "architexture_repro/artifacts/ptd_encoder_swinb_pre_ring.pt"


def run(mode, seed, num_samples, out_bundle):
    from texturesam_v2.ptd_learned import PTDLearnedTrainConfig, train_ptd_learned_models
    out_bundle = Path(out_bundle); out_bundle.parent.mkdir(parents=True, exist_ok=True)
    metrics_json = out_bundle.with_suffix(".metrics.json")
    cfg = PTDLearnedTrainConfig(
        ptd_root=PTD_ROOT, ptd_encoder_ckpt=ENC,
        out_bundle=out_bundle, out_metrics_json=metrics_json,
        descriptor_mode="hybrid_ptd", num_samples=num_samples, random_seed=seed,
    )
    t0 = time.time()
    metrics = train_ptd_learned_models(cfg)
    dt = round(time.time() - t0, 1)
    print("TRAIN_OK", json.dumps({"mode": mode, "seed": seed, "num_samples": num_samples,
                                  "seconds": dt, "metrics": metrics, "bundle": str(out_bundle)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "full"])
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--num-samples", type=int, default=900)
    ap.add_argument("--out-bundle", default="bundles/v3_smoke.pkl")
    a = ap.parse_args()
    if a.cmd == "smoke":
        run("smoke", 1337, 24, "bundles/v3_smoke.pkl")
    else:
        run("full", a.seed, a.num_samples, a.out_bundle)
