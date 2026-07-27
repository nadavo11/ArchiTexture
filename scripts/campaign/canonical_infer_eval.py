"""Canonical Path B RWTD inference + eval: learned GROUPING + SELECTOR on the canonical SAM2 bank.
No repair (per scope decision). Permutation-invariant per-image mIoU/ARI vs RWTD GT (.mat).

Usage:
  python canonical_infer_eval.py --images ~/DiffusionEdge/RWTD/image/val \
    --edge ~/DiffusionEdge/RWTD/edge/val --bank banks/rwtd_canonical_v1 \
    --bundle bundles/v3_seed1337.pkl --encoder artifacts/ptd_encoder_swinb_pre_ring.pt \
    --out results/canonical_rwtd_seed1337.csv
"""
import argparse, csv, re, json
from pathlib import Path
import numpy as np
import cv2
from scipy.io import loadmat

from texturesam_v2.consolidator import TextureSAMV2Consolidator, ConsolidationConfig, _postprocess
from texturesam_v2.features import compute_texture_feature_map
from texturesam_v2.merge import MergeConfig
from texturesam_v2.metrics import rwtd_invariant_metrics

FIXED_MERGE = MergeConfig(adjacency_dilation=3, merge_threshold=0.50, w_texture=0.65, w_boundary=0.30, w_hetero=0.20)
MASK_RE = re.compile(r"^mask_(\d+)_(.+)\.png$")


def load_gt(edge_dir, iid):
    mat = loadmat(Path(edge_dir) / f"{iid}.mat")
    gt = mat["groundTruth"][0, 0]
    seg = np.asarray(gt["Segmentation"][0, 0], dtype=np.uint8)
    return (seg == seg.flat[0]).astype(np.uint8)  # binary; metric is permutation-invariant


def load_bank(bank_dir, iid, shape, max_prop=40):
    props = []
    for f in sorted(Path(bank_dir).glob(f"mask_*_{iid}.png")):
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        if m.shape != shape:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        props.append((m > 127).astype(np.uint8))
    props.sort(key=lambda a: -int(a.sum()))
    return props[:max_prop]


def select_single(cons, image_rgb, proposals):
    clean = [p for p in proposals if int(p.sum()) >= cons.cfg.min_area]
    if not clean:
        return np.zeros(image_rgb.shape[:2], np.uint8)
    fm = compute_texture_feature_map(image_rgb)
    desc = cons._build_descriptors(image_rgb=image_rgb, feat_map=fm, proposals=clean)
    scores = cons.learned_models.score_components(image_rgb=image_rgb, components=clean,
                                                  proposals=clean, descriptors=desc, feature_map=fm)
    idx = int(np.argmax(np.asarray(scores, np.float32)))
    return _postprocess(clean[idx], cons.cfg).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--edge", required=True)
    ap.add_argument("--bank", required=True); ap.add_argument("--bundle", required=True)
    ap.add_argument("--encoder", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-prop", type=int, default=40)
    ap.add_argument("--max-images", type=int, default=0)
    a = ap.parse_args()
    cfg = ConsolidationConfig(min_area=32, close_kernel=5, keep_largest_component=True,
                              hole_area_threshold=64, descriptor_mode="hybrid_ptd",
                              ptd_checkpoint=Path(a.encoder), ptd_device="cuda",
                              ptd_use_ring_context=True, ptd_ring_dilation=9, ptd_ring_min_pixels=24,
                              learned_bundle=Path(a.bundle), merge=FIXED_MERGE,
                              objective_lambda=0.45, objective_mu=0.30)
    cons = TextureSAMV2Consolidator(cfg)
    import torch, time as _t
    try:
        dev = next(cons.ptd_encoder.model.parameters()).device
        print('ENCODER_DEVICE', dev, flush=True)
    except Exception as e:
        print('ENCODER_DEVICE_UNKNOWN', e, flush=True)
    rows = []
    imgs = sorted(Path(a.images).glob("*.jpg")) + sorted(Path(a.images).glob("*.png"))
    for p in imgs:
        iid = p.stem
        edge = Path(a.edge) / f"{iid}.mat"
        if not edge.exists():
            continue
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        gt = load_gt(a.edge, iid)
        if gt.shape != rgb.shape[:2]:
            gt = cv2.resize(gt, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        props = load_bank(a.bank, iid, rgb.shape[:2], a.max_prop)
        if not props:
            rows.append({"image_id": iid, "n_prop": 0, "group_miou": 0, "group_ari": 0, "sel_miou": 0, "sel_ari": 0})
            continue
        _t0=_t.time()
        gmask, _ = cons(rgb, props)
        gm = rwtd_invariant_metrics(gmask, gt)
        smask = select_single(cons, rgb, props)
        sm = rwtd_invariant_metrics(smask, gt)
        rows.append({"image_id": iid, "n_prop": len(props),
                     "group_miou": round(gm.iou, 4), "group_ari": round(gm.ari, 4),
                     "sel_miou": round(sm.iou, 4), "sel_ari": round(sm.ari, 4)})
        print(f"img {iid} n={len(props)} t={round(_t.time()-_t0,2)}s", flush=True)
        if a.max_images and len(rows) >= a.max_images:
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    def mean(k): return round(float(np.mean([r[k] for r in rows])), 4)
    summ = {"n": len(rows), "group_miou": mean("group_miou"), "group_ari": mean("group_ari"),
            "sel_miou": mean("sel_miou"), "sel_ari": mean("sel_ari"), "bundle": a.bundle, "bank": a.bank}
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summ, indent=2))
    print("CANON_EVAL", json.dumps(summ))


if __name__ == "__main__":
    main()
