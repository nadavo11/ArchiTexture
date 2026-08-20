from __future__ import annotations

import json
import re
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


class TextureVLMHelper:
    """Optional VLM helper for texture-only phrase proposal.

    If transformers models are unavailable, this helper falls back to a deterministic
    handcrafted phrase generator so the pipeline remains runnable.
    """

    def __init__(
        self,
        model_name: str = "Salesforce/blip2-opt-2.7b",
        device: str = "cuda",
        scan_cfg: dict[str, Any] | None = None,
        vlm_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.available = False
        self.backend = "heuristic"
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self.scan_cfg = scan_cfg or {}
        self.vlm_cfg = vlm_cfg or {}

        # Defaults for non-VLM region scanning.
        self.patch_sizes: list[int] = [int(x) for x in self.scan_cfg.get("patch_sizes", [24, 40, 64, 96])]
        self.stride_ratio: float = float(self.scan_cfg.get("stride_ratio", 0.5))
        self.edge_guidance_weight: float = float(self.scan_cfg.get("edge_guidance_weight", 0.35))
        self.min_region_area_ratio: float = float(self.scan_cfg.get("min_region_area_ratio", 0.03))
        self.max_patch_samples: int = int(self.scan_cfg.get("max_patch_samples", 4500))
        self.smooth_kernel: int = int(self.scan_cfg.get("smooth_kernel", 5))
        self.random_state: int = int(self.scan_cfg.get("random_state", 123))
        self.qwen_max_new_tokens: int = int(self.vlm_cfg.get("max_new_tokens", 192))
        self.qwen_region_max_new_tokens: int = int(self.vlm_cfg.get("region_max_new_tokens", 80))
        self.qwen_region_margin_ratio: float = float(self.vlm_cfg.get("region_margin_ratio", 0.10))
        self.qwen_use_region_refine: bool = bool(self.vlm_cfg.get("region_refine", True))
        self.qwen_num_region_desc: int = int(self.vlm_cfg.get("region_max", 4))
        self.qwen_temperature: float = float(self.vlm_cfg.get("temperature", 0.0))
        self.qwen_top_p: float = float(self.vlm_cfg.get("top_p", 0.9))

        model_l = model_name.lower()
        if "qwen" in model_l:
            self._init_qwen_backend(model_name=model_name, device=device)
        if not self.available:
            self._init_blip_backend(model_name=model_name, device=device)
        if not self.available:
            self.backend = "heuristic_scan"

    def _init_blip_backend(self, model_name: str, device: str) -> None:
        try:
            from transformers import Blip2ForConditionalGeneration, Blip2Processor
            import torch

            self._processor = Blip2Processor.from_pretrained(model_name)
            self._model = Blip2ForConditionalGeneration.from_pretrained(model_name)
            self._model.to(device)
            self._model.eval()
            self.available = True
            self.backend = "blip2"
            self._torch = torch
        except Exception:
            self.available = False

    def _init_qwen_backend(self, model_name: str, device: str) -> None:
        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            dtype_s = str(self.vlm_cfg.get("torch_dtype", "bfloat16")).lower()
            if dtype_s == "float16":
                dtype = torch.float16
            elif dtype_s == "float32":
                dtype = torch.float32
            else:
                dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

            load_kwargs: dict[str, Any] = {
                "torch_dtype": dtype,
                "trust_remote_code": True,
            }
            device_map = self.vlm_cfg.get("device_map", None)
            if device_map:
                load_kwargs["device_map"] = device_map
            use_4bit = bool(self.vlm_cfg.get("use_4bit", False))
            if use_4bit:
                try:
                    from transformers import BitsAndBytesConfig

                    load_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=dtype,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                    )
                    # with quantization, rely on accelerate placement
                    load_kwargs["device_map"] = load_kwargs.get("device_map", "auto")
                except Exception:
                    pass

            self._processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
            self._model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, **load_kwargs)
            if not load_kwargs.get("device_map"):
                self._model.to(device)
            self._model.eval()
            self.available = True
            self.backend = "qwen3_vl"
            self._torch = torch
        except Exception:
            self.available = False

    @staticmethod
    def _zscore(x: np.ndarray) -> np.ndarray:
        mu = x.mean(axis=0, keepdims=True)
        sd = np.maximum(x.std(axis=0, keepdims=True), 1e-6)
        return (x - mu) / sd

    @staticmethod
    def _build_channels(image_rgb: np.ndarray) -> dict[str, np.ndarray]:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))

        k = 11
        mean = cv2.boxFilter(gray, ddepth=-1, ksize=(k, k), normalize=True)
        sq_mean = cv2.boxFilter(gray * gray, ddepth=-1, ksize=(k, k), normalize=True)
        local_std = np.sqrt(np.maximum(sq_mean - mean * mean, 0.0))
        return {
            "gray": gray,
            "lab": lab,
            "hsv": hsv,
            "gx": gx,
            "gy": gy,
            "grad": grad,
            "lap": lap,
            "local_std": local_std,
        }

    @staticmethod
    def _patch_positions(limit: int, patch: int, stride: int) -> list[int]:
        if limit <= patch:
            return [0]
        pos = list(range(0, limit - patch + 1, stride))
        if pos[-1] != limit - patch:
            pos.append(limit - patch)
        return pos

    def _extract_patch_descriptors(
        self,
        channels: dict[str, np.ndarray],
        patch_sizes: list[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = channels["gray"].shape
        feats: list[np.ndarray] = []
        rects: list[tuple[int, int, int, int]] = []
        scales: list[int] = []

        for ps in patch_sizes:
            ps = int(max(12, min(ps, min(h, w))))
            stride = int(max(6, round(ps * self.stride_ratio)))
            ys = self._patch_positions(h, ps, stride)
            xs = self._patch_positions(w, ps, stride)
            for y0 in ys:
                y1 = y0 + ps
                for x0 in xs:
                    x1 = x0 + ps
                    sl = np.s_[y0:y1, x0:x1]
                    lab_p = channels["lab"][sl]
                    hsv_p = channels["hsv"][sl]
                    grad_p = channels["grad"][sl]
                    lap_p = channels["lap"][sl]
                    std_p = channels["local_std"][sl]
                    gx_p = channels["gx"][sl]
                    gy_p = channels["gy"][sl]

                    l_mean = float(lab_p[..., 0].mean())
                    a_mean = float(lab_p[..., 1].mean())
                    b_mean = float(lab_p[..., 2].mean())
                    l_std = float(lab_p[..., 0].std())
                    a_std = float(lab_p[..., 1].std())
                    b_std = float(lab_p[..., 2].std())

                    sat = float((hsv_p[..., 1] / 255.0).mean())
                    val = float((hsv_p[..., 2] / 255.0).mean())
                    grad_mean = float(grad_p.mean())
                    grad_std = float(grad_p.std())
                    lap_mean = float(lap_p.mean())
                    contrast = float(std_p.mean())
                    gx_abs = float(np.abs(gx_p).mean())
                    gy_abs = float(np.abs(gy_p).mean())
                    anis = abs(gx_abs - gy_abs) / (gx_abs + gy_abs + 1e-6)

                    # Gradient orientation histogram (6 bins), weighted by grad.
                    ang = (np.arctan2(gy_p, gx_p) + np.pi) / (2.0 * np.pi)
                    hist, _ = np.histogram(ang, bins=6, range=(0.0, 1.0), weights=grad_p + 1e-6)
                    hist = hist.astype(np.float32)
                    hist /= float(hist.sum() + 1e-6)

                    feat = np.array(
                        [
                            l_mean,
                            a_mean,
                            b_mean,
                            l_std,
                            a_std,
                            b_std,
                            sat,
                            val,
                            grad_mean,
                            grad_std,
                            lap_mean,
                            contrast,
                            gx_abs,
                            gy_abs,
                            anis,
                            *hist.tolist(),
                        ],
                        dtype=np.float32,
                    )
                    feats.append(feat)
                    rects.append((y0, y1, x0, x1))
                    scales.append(ps)

        if not feats:
            # Safety fallback.
            ps = int(max(12, min(min(h, w) // 2, min(h, w))))
            feats = [np.zeros((21,), dtype=np.float32)]
            rects = [(0, ps, 0, ps)]
            scales = [ps]

        f = np.stack(feats, axis=0)
        r = np.array(rects, dtype=np.int32)
        s = np.array(scales, dtype=np.int32)

        if f.shape[0] > self.max_patch_samples:
            rng = np.random.default_rng(self.random_state)
            keep = rng.choice(f.shape[0], size=self.max_patch_samples, replace=False)
            f = f[keep]
            r = r[keep]
            s = s[keep]
        return f, r, s

    def _edge_guided_region_count(
        self,
        gray: np.ndarray,
        min_regions: int,
        max_regions: int,
    ) -> int:
        g = (gray * 255.0).astype(np.uint8)
        g = cv2.GaussianBlur(g, (5, 5), 0)
        edges = cv2.Canny(g, 60, 140)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=1)
        inv = (edges == 0).astype(np.uint8)
        num, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)

        h, w = gray.shape
        a_min = max(64, int(self.min_region_area_ratio * h * w))
        a_max = int(0.85 * h * w)
        count = 0
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if a_min <= area <= a_max:
                count += 1
        if count <= 0:
            count = min_regions
        return int(max(min_regions, min(max_regions, count)))

    def _choose_k(
        self,
        feats: np.ndarray,
        min_regions: int,
        max_regions: int,
    ) -> int:
        if feats.shape[0] < 20:
            return min_regions

        fz = self._zscore(feats)
        rng = np.random.default_rng(self.random_state)
        if fz.shape[0] > 2000:
            idx = rng.choice(fz.shape[0], size=2000, replace=False)
            fit = fz[idx]
        else:
            fit = fz

        best_k = int(min_regions)
        best_score = -1.0
        for k in range(int(min_regions), int(max_regions) + 1):
            if k < 2 or k >= fit.shape[0]:
                continue
            km = KMeans(n_clusters=k, n_init=8, random_state=self.random_state)
            y = km.fit_predict(fit)
            uniq, cnt = np.unique(y, return_counts=True)
            if len(uniq) < 2:
                continue
            try:
                sil = float(silhouette_score(fit, y))
            except Exception:
                sil = -1.0
            min_frac = float(cnt.min()) / float(cnt.sum() + 1e-6)
            balance_penalty = 0.25 * max(0.0, 0.03 - min_frac)
            score = sil - balance_penalty
            if score > best_score:
                best_score = score
                best_k = int(k)
        return int(best_k)

    @staticmethod
    def _fill_unassigned(labels: np.ndarray) -> np.ndarray:
        out = labels.astype(np.int32).copy()
        bad = out <= 0
        if not np.any(bad):
            return out
        good = ~bad
        if not np.any(good):
            out[:] = 1
            return out
        _, inds = distance_transform_edt(bad, return_indices=True)
        rr, cc = inds
        out[bad] = out[rr[bad], cc[bad]]
        return out

    def _postprocess_labels(self, labels: np.ndarray) -> np.ndarray:
        out = labels.astype(np.int32).copy()
        h, w = out.shape
        area_thr = max(64, int(self.min_region_area_ratio * h * w))

        # Remove tiny islands per label.
        for lid in [int(x) for x in np.unique(out) if int(x) > 0]:
            m = (out == lid).astype(np.uint8)
            n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            for i in range(1, n):
                if int(stats[i, cv2.CC_STAT_AREA]) < area_thr:
                    out[cc == i] = 0

        out = self._fill_unassigned(out)

        if self.smooth_kernel >= 3:
            k = int(self.smooth_kernel if self.smooth_kernel % 2 == 1 else self.smooth_kernel + 1)
            med = cv2.medianBlur(out.astype(np.uint8), k)
            out = med.astype(np.int32)
            out = self._fill_unassigned(out)

        # Relabel to contiguous [1..N]
        uniq = [int(x) for x in np.unique(out) if int(x) > 0]
        remap = {u: i + 1 for i, u in enumerate(uniq)}
        out2 = np.zeros_like(out, dtype=np.int32)
        for u, v in remap.items():
            out2[out == u] = v
        return out2

    def _patch_vote_label_map(
        self,
        feats: np.ndarray,
        rects: np.ndarray,
        scales: np.ndarray,
        k: int,
        image_hw: tuple[int, int],
    ) -> np.ndarray:
        h, w = image_hw
        fz = self._zscore(feats)
        km = KMeans(n_clusters=int(k), n_init=10, random_state=self.random_state)
        y = km.fit_predict(fz).astype(np.int32)
        centers = km.cluster_centers_
        dists = np.linalg.norm(fz - centers[y], axis=1)
        s = np.std(dists) + 1e-6
        conf = np.exp(-(dists / s))

        score = np.zeros((int(k), h, w), dtype=np.float32)
        median_scale = float(np.median(scales)) if len(scales) else 1.0
        for i in range(feats.shape[0]):
            c = int(y[i])
            y0, y1, x0, x1 = [int(v) for v in rects[i]]
            scale_w = float(scales[i]) / max(1.0, median_scale)
            w_i = float(conf[i]) * (0.7 + 0.3 * scale_w)
            score[c, y0:y1, x0:x1] += w_i

        # Mild channel smoothing to avoid checkerboard artifacts from patch votes.
        for c in range(score.shape[0]):
            score[c] = cv2.GaussianBlur(score[c], (0, 0), sigmaX=1.2, sigmaY=1.2)

        score_sum = np.sum(score, axis=0)
        labels = np.argmax(score, axis=0).astype(np.int32) + 1
        labels[score_sum <= 1e-6] = 0
        return self._postprocess_labels(labels)

    @staticmethod
    def _dominant_hue_name(hue_deg: float, sat: float, val: float) -> str:
        if sat < 0.16:
            if val < 0.28:
                return "charcoal"
            if val > 0.78:
                return "off-white"
            return "gray"
        h = hue_deg % 360.0
        if h < 20 or h >= 345:
            return "crimson" if val > 0.45 else "burgundy"
        if h < 45:
            return "amber" if val > 0.45 else "rust"
        if h < 70:
            return "ochre" if val < 0.55 else "golden"
        if h < 155:
            return "emerald" if sat > 0.45 else "olive"
        if h < 195:
            return "teal"
        if h < 255:
            return "cobalt" if val > 0.42 else "navy"
        if h < 300:
            return "violet"
        return "magenta"

    @staticmethod
    def _tone_phrase(sat: float, val: float, spec: float) -> str:
        if spec >= 0.14 and val >= 0.45:
            base = "semi-gloss highlights"
        elif val <= 0.28:
            base = "low-luminance matte finish"
        elif val >= 0.78:
            base = "high-key bright finish"
        else:
            base = "matte diffuse finish"
        if sat >= 0.52:
            return f"{base}, high chroma"
        if sat <= 0.20:
            return f"{base}, desaturated"
        return f"{base}, moderate chroma"

    @staticmethod
    def _granularity_phrase(rough: float, contrast: float, stats: dict[str, float]) -> str:
        if rough >= stats["rough_hi"] and contrast >= stats["contrast_hi"]:
            return "coarse, high-frequency granules"
        if rough >= stats["rough_hi"]:
            return "coarse granular microstructure"
        if rough <= stats["rough_lo"] and contrast <= stats["contrast_lo"]:
            return "smooth low-frequency texture"
        if rough <= stats["rough_lo"]:
            return "fine-grain texture"
        return "mid-scale mixed granularity"

    @staticmethod
    def _structure_phrase(reg: dict[str, Any], stats: dict[str, float]) -> str:
        anis = float(reg["anis"])
        orient_ent = float(reg["orient_entropy"])
        lap = float(reg["lap"])
        gx = float(reg["gx_abs"])
        gy = float(reg["gy_abs"])

        if anis >= max(0.16, stats["anis_hi"]) and orient_ent <= stats["orient_lo"]:
            if gx > gy * 1.15:
                return "directional vertical striations"
            if gy > gx * 1.15:
                return "directional horizontal bands"
            return "directional ridged flow"
        if orient_ent >= stats["orient_hi"] and lap >= stats["lap_hi"]:
            return "branching vein-like filigree"
        if lap >= stats["lap_hi"] and anis < stats["anis_mid"]:
            return "speckled, cellular breakup"
        if lap <= stats["lap_lo"]:
            return "broad, softly varying patches"
        if anis >= stats["anis_mid"]:
            return "cross-directional woven lattice"
        return "irregular mottled weave"

    @staticmethod
    def _scale_disambiguator(area_ratio: float) -> str:
        if area_ratio >= 0.34:
            return "large continuous coverage"
        if area_ratio <= 0.12:
            return "small fragmented coverage"
        return "medium coverage"

    @staticmethod
    def _variation_phrase(reg: dict[str, Any], stats: dict[str, float]) -> str:
        hue_c = float(reg["hue_concentration"])
        contrast = float(reg["contrast"])
        orient_e = float(reg["orient_entropy"])

        color_var = "tight single-hue field" if hue_c >= 0.80 else ("broad multi-hue drift" if hue_c <= 0.48 else "moderate hue drift")
        if contrast >= stats["contrast_hi"]:
            contrast_var = "sharp micro-contrast"
        elif contrast <= stats["contrast_lo"]:
            contrast_var = "soft low-contrast transitions"
        else:
            contrast_var = "moderate local contrast"
        if orient_e >= stats["orient_hi"]:
            orient_var = "multi-directional orientation flow"
        elif orient_e <= stats["orient_lo"]:
            orient_var = "coherent orientation flow"
        else:
            orient_var = "mixed orientation flow"
        return f"{color_var}, {contrast_var}, {orient_var}"

    def _scan_region_stats(self, image_rgb: np.ndarray, labels: np.ndarray) -> list[dict[str, Any]]:
        ch = self._build_channels(image_rgb)
        h, w = labels.shape
        regs: list[dict[str, Any]] = []

        for lid in [int(x) for x in np.unique(labels) if int(x) > 0]:
            m = labels == lid
            area = float(m.mean())
            if area < self.min_region_area_ratio * 0.8:
                continue
            ys, xs = np.where(m)
            cy = float(ys.mean() / max(1, h - 1))
            cx = float(xs.mean() / max(1, w - 1))
            gx_abs = float(np.abs(ch["gx"][m]).mean())
            gy_abs = float(np.abs(ch["gy"][m]).mean())
            h_vals = (ch["hsv"][..., 0][m].astype(np.float32) * 2.0)  # [0, 360)
            sat = float((ch["hsv"][..., 1][m] / 255.0).mean())
            val = float((ch["hsv"][..., 2][m] / 255.0).mean())
            ang = np.deg2rad(h_vals)
            c_h = float(np.cos(ang).mean())
            s_h = float(np.sin(ang).mean())
            hue_mean = float((np.rad2deg(np.arctan2(s_h, c_h)) + 360.0) % 360.0)
            hue_concentration = float(np.sqrt(c_h * c_h + s_h * s_h))

            g_ang = (np.arctan2(ch["gy"][m], ch["gx"][m]) + np.pi) / (2.0 * np.pi)
            g_w = ch["grad"][m] + 1e-6
            g_hist, _ = np.histogram(g_ang, bins=8, range=(0.0, 1.0), weights=g_w)
            g_hist = g_hist.astype(np.float32)
            g_hist /= float(g_hist.sum() + 1e-6)
            orient_entropy = float(-(g_hist * np.log(g_hist + 1e-6)).sum() / np.log(float(len(g_hist))))
            spec = float(np.quantile(ch["hsv"][..., 2][m] / 255.0, 0.98) - val)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            regs.append(
                {
                    "label_id": lid,
                    "area_ratio": area,
                    "cx": cx,
                    "cy": cy,
                    "rough": float(ch["grad"][m].mean()),
                    "lap": float(ch["lap"][m].mean()),
                    "contrast": float(ch["local_std"][m].mean()),
                    "sat": sat,
                    "val": val,
                    "hue_mean": hue_mean,
                    "hue_concentration": hue_concentration,
                    "orient_entropy": orient_entropy,
                    "spec": spec,
                    "gx_abs": gx_abs,
                    "gy_abs": gy_abs,
                    "anis": float(abs(gx_abs - gy_abs) / (gx_abs + gy_abs + 1e-6)),
                    "bbox_xyxy": [x0, y0, x1, y1],
                }
            )

        regs.sort(key=lambda r: r["area_ratio"], reverse=True)
        return regs

    @staticmethod
    def _quantile(x: np.ndarray, q: float) -> float:
        if x.size == 0:
            return 0.0
        return float(np.quantile(x, q))

    def _region_to_phrase(self, reg: dict[str, Any], stats: dict[str, float], rank: int) -> str:
        rough = float(reg["rough"])
        sat = float(reg["sat"])
        val = float(reg["val"])
        hue = float(reg["hue_mean"])
        spec = float(reg["spec"])
        area = float(reg["area_ratio"])
        gran = self._granularity_phrase(rough=rough, contrast=float(reg["contrast"]), stats=stats)
        structure = self._structure_phrase(reg=reg, stats=stats)
        tone = self._tone_phrase(sat=sat, val=val, spec=spec)
        color = self._dominant_hue_name(hue_deg=hue, sat=sat, val=val)
        scale = self._scale_disambiguator(area_ratio=area)
        variation = self._variation_phrase(reg=reg, stats=stats)
        return f"{gran}; {structure}; {tone}; {color}-dominant palette; {variation}; {scale}"

    def _phrases_from_scan(self, image_rgb: np.ndarray, labels: np.ndarray, max_regions: int) -> tuple[list[str], list[dict[str, Any]]]:
        regs = self._scan_region_stats(image_rgb=image_rgb, labels=labels)
        if not regs:
            return [], []
        regs = regs[:max_regions]

        rough = np.array([float(r["rough"]) for r in regs], dtype=np.float32)
        lap = np.array([float(r["lap"]) for r in regs], dtype=np.float32)
        anis = np.array([float(r["anis"]) for r in regs], dtype=np.float32)
        contrast = np.array([float(r["contrast"]) for r in regs], dtype=np.float32)
        orient = np.array([float(r["orient_entropy"]) for r in regs], dtype=np.float32)
        stats = {
            "rough_lo": self._quantile(rough, 0.33),
            "rough_hi": self._quantile(rough, 0.66),
            "lap_lo": self._quantile(lap, 0.33),
            "lap_hi": self._quantile(lap, 0.66),
            "anis_hi": self._quantile(anis, 0.66),
            "anis_mid": self._quantile(anis, 0.50),
            "contrast_lo": self._quantile(contrast, 0.33),
            "contrast_hi": self._quantile(contrast, 0.66),
            "orient_lo": self._quantile(orient, 0.33),
            "orient_hi": self._quantile(orient, 0.66),
        }

        phrases: list[str] = []
        for i, reg in enumerate(regs, start=1):
            p = self._region_to_phrase(reg=reg, stats=stats, rank=i)
            if any(self._token_jaccard(p, q) >= 0.70 for q in phrases):
                # Force textual diversity when two regions are visually close.
                p = f"{p}; rank-{i} cue {self._scale_disambiguator(float(reg['area_ratio']))}"
            reg["phrase"] = p
            reg["rank"] = i
            phrases.append(p)
        return phrases, regs

    @staticmethod
    def _heuristic_phrases(image_rgb: np.ndarray, topk: int = 8) -> list[str]:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        sobx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        soby = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gx = float(np.mean(np.abs(sobx)))
        gy = float(np.mean(np.abs(soby)))

        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        sat = float(hsv[..., 1].mean()) / 255.0

        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hue = float(((hsv[..., 0].mean()) * 2.0) % 360.0)
        val = float((hsv[..., 2] / 255.0).mean())
        color = TextureVLMHelper._dominant_hue_name(hue, sat, val)

        if lap_var > 3600:
            gran = "coarse, high-frequency granules"
        elif lap_var < 900:
            gran = "smooth low-frequency texture"
        else:
            gran = "mid-scale mixed granularity"

        if gx > 1.2 * gy:
            structure = "directional vertical striations"
        elif gy > 1.2 * gx:
            structure = "directional horizontal bands"
        else:
            structure = "irregular mottled weave"

        phrases: list[str] = [
            f"{gran}; {structure}; {color}-dominant palette",
            f"{gran}; branching micro-contours; {color} and neutral mixed tone",
            f"{structure}; matte diffuse finish; {color}-leaning color field",
        ]

        # de-duplicate, preserve order
        out: list[str] = []
        seen: set[str] = set()
        for p in phrases:
            if p not in seen:
                out.append(p)
                seen.add(p)
        return out[:topk]

    def _scan_major_textures(
        self,
        image_rgb: np.ndarray,
        min_regions: int,
        max_regions: int,
    ) -> dict[str, Any]:
        ch = self._build_channels(image_rgb)
        patch_sizes = [int(max(12, min(ps, min(image_rgb.shape[:2])))) for ps in self.patch_sizes]
        feats, rects, scales = self._extract_patch_descriptors(channels=ch, patch_sizes=patch_sizes)

        k_sil = self._choose_k(feats=feats, min_regions=min_regions, max_regions=max_regions)
        k_edge = self._edge_guided_region_count(gray=ch["gray"], min_regions=min_regions, max_regions=max_regions)
        mix = (1.0 - self.edge_guidance_weight) * float(k_sil) + self.edge_guidance_weight * float(k_edge)
        k_final = int(round(mix))
        k_final = int(max(min_regions, min(max_regions, k_final)))

        labels = self._patch_vote_label_map(feats=feats, rects=rects, scales=scales, k=k_final, image_hw=ch["gray"].shape)
        phrases, regs = self._phrases_from_scan(image_rgb=image_rgb, labels=labels, max_regions=max_regions)

        if len(phrases) < min_regions:
            extra = self._heuristic_phrases(image_rgb=image_rgb, topk=max_regions)
            for e in extra:
                if e not in phrases:
                    phrases.append(e)
                if len(phrases) >= min_regions:
                    break
        phrases = phrases[:max_regions]
        return {
            "num_regions": int(max(min_regions, min(max_regions, len(phrases)))),
            "textures": phrases,
            "labels": labels,
            "regions": regs,
            "scan_meta": {
                "k_silhouette": int(k_sil),
                "k_edge": int(k_edge),
                "k_final": int(k_final),
                "num_patches": int(feats.shape[0]),
                "patch_sizes": patch_sizes,
                "stride_ratio": float(self.stride_ratio),
            },
        }

    @staticmethod
    def _dedupe_texts(texts: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for t in texts:
            s = str(t).strip()
            if not s:
                continue
            k = s.lower()
            if k in seen:
                continue
            seen.add(k)
            out.append(s)
        return out

    @staticmethod
    def _cleanup_phrase(text: str) -> str:
        s = str(text).strip()
        s = s.replace("\n", " ")
        s = re.sub(r"\s+", " ", s)
        s = re.sub(r"^[-•\d\.\)\s]+", "", s)
        s = s.strip(" \t\r\n\"'`")
        for prefix in [
            "texture description:",
            "description:",
            "region description:",
            "answer:",
            "this region has ",
            "this texture is ",
            "the texture is ",
            "the region has ",
            "region: ",
        ]:
            if s.lower().startswith(prefix):
                s = s[len(prefix) :].strip()
        if len(s) > 190:
            s = s[:190].rsplit(" ", 1)[0]
        return s.strip(" ,.;:")

    @staticmethod
    def _phrase_usable(text: str) -> bool:
        s = str(text).strip().lower()
        if not s:
            return False
        toks = re.findall(r"[a-zA-Z]+", s)
        if len(toks) < 6:
            return False
        if len(set(toks)) < 5:
            return False
        banned_exact = {
            "fabric",
            "cloth",
            "wood",
            "metal",
            "plastic",
            "object",
            "background",
            "surface",
            "texture",
            "central area",
            "middle area",
        }
        if s in banned_exact:
            return False
        meta_tokens = {"granularity", "structural", "pattern", "finish", "color", "cue", "highlighted"}
        if len(set(toks).intersection(meta_tokens)) >= 4:
            return False
        if "structural pattern" in s and "color cue" in s:
            return False
        if "highlighted texture" in s:
            return False
        if "texture features" in s:
            return False
        return True

    @staticmethod
    def _contains_object_noun(text: str) -> bool:
        toks = {t.lower() for t in re.findall(r"[a-zA-Z]+", str(text))}
        banned = {
            "object",
            "item",
            "plate",
            "bowl",
            "dish",
            "table",
            "wall",
            "floor",
            "cup",
            "fabric",
            "cloth",
            "center",
            "central",
            "middle",
            "left",
            "right",
            "upper",
            "lower",
            "area",
            "region",
            "zone",
            "leaf",
            "leaves",
            "flower",
            "petal",
        }
        return bool(toks.intersection(banned))

    @staticmethod
    def _phrase_quality_score(text: str) -> float:
        toks = [t.lower() for t in re.findall(r"[a-zA-Z]+", str(text))]
        if not toks:
            return -1.0
        structure = {
            "granular",
            "granules",
            "striations",
            "striped",
            "bands",
            "woven",
            "lattice",
            "mottled",
            "speckled",
            "vein",
            "veinlike",
            "filigree",
            "ridged",
            "cellular",
            "patches",
        }
        finish = {
            "matte",
            "glossy",
            "gloss",
            "semi",
            "diffuse",
            "bright",
            "dark",
            "desaturated",
            "chroma",
            "finish",
        }
        color = {
            "charcoal",
            "gray",
            "off",
            "white",
            "amber",
            "rust",
            "golden",
            "ochre",
            "olive",
            "emerald",
            "teal",
            "cobalt",
            "navy",
            "violet",
            "magenta",
            "crimson",
            "burgundy",
        }
        generic_bad = {
            "surface",
            "composition",
            "design",
            "appearance",
            "form",
            "mixed",
            "organic",
            "detailed",
            "layered",
            "natural",
            "subtle",
            "structure",
        }
        tset = set(toks)
        s_hits = len(tset.intersection(structure))
        f_hits = len(tset.intersection(finish))
        c_hits = len(tset.intersection(color))
        bad_hits = len(tset.intersection(generic_bad))
        score = 1.2 * s_hits + 1.0 * f_hits + 1.1 * c_hits - 0.9 * bad_hits
        if len(toks) > 22:
            score -= 1.0 + 0.08 * float(len(toks) - 22)
        return float(score)

    def _model_input_device(self):
        if self._model is None or self._torch is None:
            return self.device
        d = getattr(self._model, "device", None)
        if d is not None and str(d) != "meta":
            return d
        dm = getattr(self._model, "hf_device_map", None)
        if isinstance(dm, dict):
            for _, v in dm.items():
                if isinstance(v, str) and v not in {"cpu", "disk", "meta"}:
                    return self._torch.device(v)
        return self._torch.device("cuda" if self._torch.cuda.is_available() and "cuda" in self.device else "cpu")

    def _qwen_generate(self, image_rgb: np.ndarray, prompt: str, max_new_tokens: int) -> str:
        if self.backend != "qwen3_vl" or self._model is None or self._processor is None:
            raise RuntimeError("Qwen backend is not initialized")

        from PIL import Image

        pil = Image.fromarray(image_rgb)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        if hasattr(self._processor, "apply_chat_template"):
            chat = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self._processor(text=[chat], images=[pil], return_tensors="pt")
        else:
            inputs = self._processor(images=[pil], text=[prompt], return_tensors="pt")

        dev = self._model_input_device()
        for k, v in list(inputs.items()):
            if hasattr(v, "to"):
                inputs[k] = v.to(dev)

        gen_kwargs: dict[str, Any] = {"max_new_tokens": int(max_new_tokens)}
        if self.qwen_temperature > 1e-6:
            gen_kwargs.update(
                {
                    "do_sample": True,
                    "temperature": float(self.qwen_temperature),
                    "top_p": float(self.qwen_top_p),
                }
            )
        else:
            gen_kwargs["do_sample"] = False

        with self._torch.no_grad():
            out = self._model.generate(**inputs, **gen_kwargs)

        if "input_ids" in inputs:
            gen_only = [o[len(i) :] for i, o in zip(inputs["input_ids"], out)]
            txt = self._processor.batch_decode(gen_only, skip_special_tokens=True)[0]
        else:
            txt = self._processor.batch_decode(out, skip_special_tokens=True)[0]
        return str(txt).strip()

    def _region_crop_for_qwen(self, image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        h, w = mask.shape
        ys, xs = np.where(mask)
        if ys.size == 0 or xs.size == 0:
            return image_rgb
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        by = max(4, int((y1 - y0) * self.qwen_region_margin_ratio))
        bx = max(4, int((x1 - x0) * self.qwen_region_margin_ratio))
        y0 = max(0, y0 - by)
        y1 = min(h, y1 + by)
        x0 = max(0, x0 - bx)
        x1 = min(w, x1 + bx)

        crop = image_rgb[y0:y1, x0:x1].copy()
        cm = mask[y0:y1, x0:x1]
        # dim outside-region pixels so the model focuses on the target texture.
        outside = ~cm
        if np.any(outside):
            dimmed = crop.copy()
            dimmed[outside] = (0.25 * dimmed[outside] + 0.75 * 128).astype(np.uint8)
            crop = dimmed
        return crop

    def _qwen_describe_regions(self, image_rgb: np.ndarray, scan: dict[str, Any], n_target: int) -> tuple[list[str], list[dict[str, Any]]]:
        labels = np.asarray(scan.get("labels", np.zeros(image_rgb.shape[:2], dtype=np.int32)), dtype=np.int32)
        regs = list(scan.get("regions", []))
        out: list[str] = []
        details: list[dict[str, Any]] = []
        if labels.size == 0 or not regs:
            return out, details

        n_target = max(1, min(int(n_target), int(self.qwen_num_region_desc), len(regs)))
        for reg in regs[:n_target]:
            lid = int(reg.get("label_id", -1))
            if lid <= 0:
                continue
            m = labels == lid
            if not np.any(m):
                continue
            crop = self._region_crop_for_qwen(image_rgb=image_rgb, mask=m)
            prompt = (
                "Describe ONLY the highlighted texture. "
                "Return exactly one phrase (<20 words) containing: granularity, structural pattern, finish, and color cue. "
                "Do not mention location terms and do not mention object nouns. "
                "Avoid these literal words in the answer: texture, region, area, highlighted, cue."
            )
            try:
                raw = self._qwen_generate(crop, prompt=prompt, max_new_tokens=self.qwen_region_max_new_tokens)
            except Exception as exc:
                details.append(
                    {
                        "label_id": lid,
                        "bbox_xyxy": reg.get("bbox_xyxy", []),
                        "error": str(exc),
                    }
                )
                continue

            cleaned = self._cleanup_phrase(raw)
            if not cleaned:
                continue
            # Prevent near-duplicate text across regions by falling back to scan phrase.
            if any(self._token_jaccard(cleaned, prev) >= 0.72 for prev in out):
                alt = str(reg.get("phrase", "")).strip()
                if alt:
                    cleaned = alt
            quality = self._phrase_quality_score(cleaned)
            if (not self._phrase_usable(cleaned)) or self._contains_object_noun(cleaned) or (quality < 1.8):
                alt = str(reg.get("phrase", "")).strip()
                if alt:
                    cleaned = alt
                    quality = self._phrase_quality_score(cleaned)
            out.append(cleaned)
            details.append(
                {
                    "label_id": lid,
                    "bbox_xyxy": reg.get("bbox_xyxy", []),
                    "phrase": cleaned,
                    "phrase_quality": float(quality),
                    "raw_text": raw,
                }
            )
        return self._dedupe_texts(out), details

    @staticmethod
    def _token_jaccard(a: str, b: str) -> float:
        ta = {t for t in re.findall(r"[a-zA-Z]+", a.lower()) if len(t) > 2}
        tb = {t for t in re.findall(r"[a-zA-Z]+", b.lower()) if len(t) > 2}
        if not ta or not tb:
            return 0.0
        inter = len(ta.intersection(tb))
        union = len(ta.union(tb))
        return float(inter) / float(max(1, union))

    def _qwen_major_textures(self, image_rgb: np.ndarray, min_regions: int, max_regions: int) -> dict[str, Any]:
        scan = self._scan_major_textures(image_rgb=image_rgb, min_regions=min_regions, max_regions=max_regions)

        prompt = (
            "Analyze texture zones in this image. "
            f"Estimate number of major texture regions between {min_regions} and {max_regions}. "
            "Respond with JSON only: {\"num_regions\": <int>, \"textures\": [\"...\"]}. "
            "Each texture phrase must include four cues: granularity, structural organization, finish, and palette. "
            "Do NOT use location words (center/left/right/upper/lower), do NOT mention objects, "
            "and avoid generic instruction-like wording."
        )
        raw = self._qwen_generate(image_rgb=image_rgb, prompt=prompt, max_new_tokens=self.qwen_max_new_tokens)
        parsed = self._parse_json_block(raw)

        model_textures: list[str] = []
        n_model: int | None = None
        parse_ok = parsed is not None
        if parsed is not None:
            vals = parsed.get("textures", [])
            if isinstance(vals, list):
                tmp = [self._cleanup_phrase(str(x).lower()) for x in vals if self._cleanup_phrase(str(x))]
                model_textures = [
                    t
                    for t in tmp
                    if self._phrase_usable(t)
                    and (not self._contains_object_noun(t))
                    and self._phrase_quality_score(t) >= 1.8
                ]
            try:
                n_model = int(parsed.get("num_regions", len(model_textures)))
            except Exception:
                n_model = None

        scan_regions = int(scan.get("num_regions", min_regions))
        scan_region_count = int(len(scan.get("regions", []))) if scan.get("regions", []) else scan_regions
        if n_model is None:
            n_final = scan_regions
        else:
            n_final = int(round(0.6 * scan_regions + 0.4 * n_model))
        n_final = min(n_final, max(min_regions, scan_region_count))
        n_final = int(max(min_regions, min(max_regions, n_final)))

        region_textures: list[str] = []
        region_details: list[dict[str, Any]] = []
        if self.qwen_use_region_refine:
            region_textures, region_details = self._qwen_describe_regions(
                image_rgb=image_rgb,
                scan=scan,
                n_target=n_final,
            )

        all_textures = self._dedupe_texts(region_textures + model_textures + list(scan.get("textures", [])))
        if len(all_textures) < n_final:
            fallback = self._heuristic_phrases(image_rgb=image_rgb, topk=max_regions)
            all_textures = self._dedupe_texts(all_textures + fallback)
        # Prefer usable phrases; keep scan-backed phrases as a safety net.
        scan_textures = list(scan.get("textures", []))
        usable = [t for t in all_textures if self._phrase_usable(t) or t in scan_textures]
        if usable:
            all_textures = usable
        all_textures = all_textures[:n_final]

        return {
            "num_regions": int(max(min_regions, min(max_regions, len(all_textures)))),
            "textures": all_textures,
            "backend": self.backend,
            "raw_text": raw,
            "parse_ok": bool(parse_ok),
            "scan_meta": scan.get("scan_meta", {}),
            "scan_regions": scan.get("regions", []),
            "qwen_region_details": region_details,
        }

    @staticmethod
    def _parse_json_block(text: str) -> dict[str, Any] | None:
        m = re.search(r"\{[\s\S]*\}", text)
        if not m:
            return None
        raw = m.group(0)
        try:
            return json.loads(raw)
        except Exception:
            return None

    def _vlm_major_textures(
        self,
        image_rgb: np.ndarray,
        min_regions: int,
        max_regions: int,
    ) -> dict[str, Any]:
        if self.backend == "qwen3_vl":
            return self._qwen_major_textures(image_rgb=image_rgb, min_regions=min_regions, max_regions=max_regions)

        from PIL import Image

        prompt = (
            "You are a texture analyst. Determine the number of major texture regions. "
            f"Return ONLY JSON with keys num_regions and textures. num_regions must be between {min_regions} and {max_regions}. "
            "textures must be a list of short texture-only descriptions, no object nouns. "
            "Example: {\"num_regions\": 3, \"textures\": [\"smooth glossy surface with fine fibers\", \"coarse woven grid with shadow valleys\", \"rough speckled grain\"]}"
        )
        pil = Image.fromarray(image_rgb)
        inputs = self._processor(images=pil, text=prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=160)
        text = self._processor.batch_decode(out, skip_special_tokens=True)[0].strip()

        parsed = self._parse_json_block(text)
        if parsed is None:
            scan = self._scan_major_textures(image_rgb=image_rgb, min_regions=min_regions, max_regions=max_regions)
            phrases = list(scan.get("textures", []))
            return {
                "num_regions": int(min(max(len(phrases), min_regions), max_regions)),
                "textures": phrases[:max_regions],
                "backend": self.backend,
                "raw_text": text,
                "parse_ok": False,
                "scan_meta": scan.get("scan_meta", {}),
                "scan_regions": scan.get("regions", []),
            }

        textures = parsed.get("textures", [])
        if not isinstance(textures, list):
            textures = []
        textures = [str(x).strip().lower() for x in textures if str(x).strip()]
        textures = textures[:max_regions]

        n = parsed.get("num_regions", len(textures))
        try:
            n = int(n)
        except Exception:
            n = len(textures)
        n = max(int(min_regions), min(int(max_regions), int(n)))

        # If VLM returns near-duplicates or under-populated list, blend with scan-based cues.
        uniq_ratio = (len(set(textures)) / max(1, len(textures))) if textures else 0.0
        if len(textures) < n or uniq_ratio < 0.75:
            scan = self._scan_major_textures(image_rgb=image_rgb, min_regions=min_regions, max_regions=max_regions)
            extra = list(scan.get("textures", []))
            for e in extra:
                if e not in textures:
                    textures.append(e)
                if len(textures) >= n:
                    break
        textures = textures[:n]
        return {
            "num_regions": int(n),
            "textures": textures,
            "backend": self.backend,
            "raw_text": text,
            "parse_ok": True,
        }

    def describe_major_textures(
        self,
        image_rgb: np.ndarray,
        min_regions: int = 2,
        max_regions: int = 6,
    ) -> dict[str, Any]:
        if self.available:
            try:
                return self._vlm_major_textures(image_rgb=image_rgb, min_regions=min_regions, max_regions=max_regions)
            except Exception:
                pass

        scan = self._scan_major_textures(
            image_rgb=image_rgb,
            min_regions=min_regions,
            max_regions=max_regions,
        )
        phrases = list(scan.get("textures", []))
        num_regions = int(scan.get("num_regions", max(min_regions, min(max_regions, len(phrases)))))
        return {
            "num_regions": int(num_regions),
            "textures": phrases[:num_regions],
            "backend": "heuristic_scan",
            "raw_text": "",
            "parse_ok": False,
            "scan_meta": scan.get("scan_meta", {}),
            "scan_regions": scan.get("regions", []),
        }

    def describe_texture_phrases(self, image_rgb: np.ndarray, topk: int = 8) -> list[str]:
        desc = self.describe_major_textures(image_rgb=image_rgb, min_regions=2, max_regions=max(2, int(topk)))
        phrases = list(desc.get("textures", []))
        if not phrases:
            return self._heuristic_phrases(image_rgb, topk=topk)
        return phrases[:topk]
