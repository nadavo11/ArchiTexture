"""Official-algorithm SAM2 AutomaticMaskGenerator proposal-bank regeneration for RWTD-256.

Reconstruction (not deployed-exact): the deployed multibank's merge/cap params are unrecorded.
We run the published SAM2 AMG over the 256 RWTD images with a small param grid and select the
config whose per-image proposal-count distribution best matches the retained oracle target
(mean 38.05, median 36, min 29, max 51, std 5.27). Documented as a reconstruction.

Modes:
  sweep  --sample N   : run each config on N images, report count stats + distance to target.
  build  --config KEY : run the chosen config on all images, write masks mask_<idx>_<id>.png.

Usage:
  python sam2_amg_sweep.py sweep --images ~/DiffusionEdge/RWTD/image/val --sample 40 --out sweep.json
  python sam2_amg_sweep.py build --images ~/DiffusionEdge/RWTD/image/val --config B --out-root banks/reconB
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import cv2
import torch

TARGET = {"mean": 38.05, "median": 36.0, "min": 29, "max": 51, "std": 5.27}

# a few plausible official-AMG configs (points_per_side, pred_iou_thresh, stability, crop_layers, min_area)
CONFIGS = {
    "A_default":   dict(points_per_side=32, pred_iou_thresh=0.88, stability_score_thresh=0.95, crop_n_layers=0, min_mask_region_area=0),
    "B_mid":       dict(points_per_side=32, pred_iou_thresh=0.80, stability_score_thresh=0.90, crop_n_layers=0, min_mask_region_area=100),
    "C_dense":     dict(points_per_side=48, pred_iou_thresh=0.80, stability_score_thresh=0.92, crop_n_layers=0, min_mask_region_area=100),
    "D_denser":    dict(points_per_side=64, pred_iou_thresh=0.82, stability_score_thresh=0.92, crop_n_layers=1, min_mask_region_area=200),
}


def build_generator(cfg):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2_hf
    model = build_sam2_hf("facebook/sam2.1-hiera-large", device="cuda")
    return SAM2AutomaticMaskGenerator(
        model, points_per_side=cfg["points_per_side"], pred_iou_thresh=cfg["pred_iou_thresh"],
        stability_score_thresh=cfg["stability_score_thresh"], crop_n_layers=cfg["crop_n_layers"],
        min_mask_region_area=cfg["min_mask_region_area"], output_mode="binary_mask")


def list_images(d):
    return sorted([p for p in Path(d).glob("*.jpg")] + [p for p in Path(d).glob("*.png")],
                  key=lambda p: (len(p.stem), p.stem))


def stats(counts):
    a = np.array(counts, float)
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                std=float(a.std()), min=int(a.min()), max=int(a.max()))


def dist_to_target(s):
    return abs(s["mean"] - TARGET["mean"]) + abs(s["median"] - TARGET["median"]) + 0.5 * abs(s["std"] - TARGET["std"])


def sweep(args):
    imgs = list_images(args.images)[: args.sample]
    out = {"target": TARGET, "sample_n": len(imgs), "configs": {}}
    for key, cfg in CONFIGS.items():
        gen = build_generator(cfg)
        counts = []
        t0 = time.time()
        for p in imgs:
            im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                masks = gen.generate(im)
            counts.append(len(masks))
        s = stats(counts)
        s["seconds"] = round(time.time() - t0, 1)
        s["dist_to_target"] = round(dist_to_target(s), 3)
        s["config"] = cfg
        out["configs"][key] = s
        print(f"[{key}] mean={s['mean']:.1f} median={s['median']:.0f} std={s['std']:.1f} "
              f"min={s['min']} max={s['max']} dist={s['dist_to_target']} ({s['seconds']}s)")
        del gen; torch.cuda.empty_cache()
    best = min(out["configs"], key=lambda k: out["configs"][k]["dist_to_target"])
    out["selected"] = best
    print("SELECTED:", best)
    Path(args.out).write_text(json.dumps(out, indent=2))
    return out


def build(args):
    cfg = CONFIGS[args.config]
    gen = build_generator(cfg)
    out_root = Path(args.out_root); out_root.mkdir(parents=True, exist_ok=True)
    manifest = []
    counts = []
    for p in list_images(args.images):
        iid = p.stem
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            masks = gen.generate(im)
        masks = sorted(masks, key=lambda m: -int(m["area"]))
        for idx, m in enumerate(masks):
            seg = (m["segmentation"].astype(np.uint8)) * 255
            cv2.imwrite(str(out_root / f"mask_{idx}_{iid}.png"), seg)
        counts.append(len(masks))
        manifest.append({"image_id": iid, "n_proposals": len(masks)})
    s = stats(counts)
    (out_root.parent / f"{out_root.name}_manifest.json").write_text(
        json.dumps({"config_key": args.config, "config": cfg, "stats": s, "manifest": manifest}, indent=2))
    print(f"BUILT {out_root}: images={s['n']} mean={s['mean']:.1f} median={s['median']:.0f} "
          f"std={s['std']:.1f} min={s['min']} max={s['max']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    sp = sub.add_parser("sweep"); sp.add_argument("--images", required=True); sp.add_argument("--sample", type=int, default=40); sp.add_argument("--out", default="sweep.json")
    bp = sub.add_parser("build"); bp.add_argument("--images", required=True); bp.add_argument("--config", required=True); bp.add_argument("--out-root", required=True)
    a = ap.parse_args()
    (sweep if a.mode == "sweep" else build)(a)
