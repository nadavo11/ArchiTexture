from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from texow_sam.utils.io import ensure_dir, hash_text, read_mask_binary, write_rgb


@dataclass
class OWMaskPrediction:
    mask: np.ndarray
    score: float
    prompt: str
    info: dict[str, Any]


class OpenWorldSAMWrapper:
    """OpenWorldSAM inference wrapper with robust backend handling.

    Backends:
    1) command: user-provided infer_cmd_template
    2) python_api: auto-discovered Python API from OpenWorldSAM repo path
    3) owsam_demo_referring: official OpenWorldSAM demo API for free-form referring prompts

    Notes:
    - This wrapper does not assume a fixed OpenWorldSAM API because upstream can change.
    - If unavailable, methods raise a clear RuntimeError.
    """

    def __init__(
        self,
        repo_path: Path | None,
        cache_dir: Path,
        device: str = "cuda",
        precision: str = "fp16",
        batch_size: int = 1,
        infer_cmd_template: str = "",
        command_timeout_sec: int = 180,
        demo_config_file: str = "",
        weights_path: str = "",
    ) -> None:
        self.repo_path = repo_path
        self.cache_dir = ensure_dir(cache_dir)
        self.device = device
        self.precision = precision
        self.batch_size = batch_size
        self.infer_cmd_template = infer_cmd_template.strip()
        self.command_timeout_sec = int(command_timeout_sec)
        self.demo_config_file = demo_config_file.strip()
        self.weights_path = weights_path.strip()

        self.backend = "unavailable"
        self.available = False
        self.init_message = ""

        self._predictor: Any = None
        self._predict_fn: Any = None
        self._ow_demo_utils: Any = None
        self._ow_cfg: Any = None
        self._ow_model: Any = None

        self._init_backend()

    def _init_demo_backend(self) -> None:
        if self.repo_path is None:
            raise RuntimeError("repo_path is required for demo backend")

        import importlib

        demo_utils = importlib.import_module("demo.inference_utils")
        cfg_file = (
            Path(self.demo_config_file).expanduser()
            if self.demo_config_file
            else (self.repo_path / "configs" / "refcoco" / "Open-World-SAM2-CrossAttention.yaml")
        )
        weights = (
            Path(self.weights_path).expanduser()
            if self.weights_path
            else (self.repo_path / "checkpoints" / "model_final_refcocog.pth")
        )

        if not cfg_file.exists():
            raise FileNotFoundError(f"OpenWorldSAM demo config not found: {cfg_file}")
        if not weights.exists():
            raise FileNotFoundError(f"OpenWorldSAM checkpoint not found: {weights}")

        old_cwd = Path.cwd()
        try:
            os.chdir(self.repo_path)
            cfg = demo_utils.setup_cfg(
                config_file=str(cfg_file),
                weights=str(weights),
                device=self.device,
                opts=None,
            )
            cfg.MODEL.OpenWorldSAM2.TEST.INSTANCE_ON = False
            cfg.MODEL.OpenWorldSAM2.TEST.SEMANTIC_ON = False
            cfg.MODEL.OpenWorldSAM2.TEST.PANOPTIC_ON = False
            cfg.MODEL.OpenWorldSAM2.TEST.REFER_ON = True
            model = demo_utils.load_model(cfg)
        finally:
            os.chdir(old_cwd)

        self._ow_demo_utils = demo_utils
        self._ow_cfg = cfg
        self._ow_model = model
        self.backend = "owsam_demo_referring"
        self.available = True
        self.init_message = f"Using demo referring API cfg={cfg_file.name} weights={weights.name}"

    def _init_backend(self) -> None:
        if self.infer_cmd_template:
            self.backend = "command"
            self.available = True
            self.init_message = "Using command-template backend"
            return

        if self.repo_path is None or not self.repo_path.exists():
            self.available = False
            self.backend = "unavailable"
            self.init_message = (
                "OpenWorldSAM path missing. Set openworldsam.repo_submodule_or_path or infer_cmd_template."
            )
            return

        # Try python API discovery.
        try:
            rp = str(self.repo_path.resolve())
            if rp not in sys.path:
                sys.path.insert(0, rp)

            # Best-effort import probing.
            candidates = ["openworldsam", "open_world_sam", "inference"]
            module = None
            for name in candidates:
                try:
                    module = __import__(name)
                    break
                except Exception:
                    continue

            if module is None:
                raise ImportError("Could not import a known OpenWorldSAM module entrypoint")

            # common variants
            if hasattr(module, "OpenWorldSAMPredictor"):
                cls = getattr(module, "OpenWorldSAMPredictor")
                self._predictor = cls(device=self.device, precision=self.precision)
                self.backend = "python_api"
                self.available = True
                self.init_message = "Using OpenWorldSAMPredictor"
                return

            if hasattr(module, "build_predictor"):
                self._predictor = module.build_predictor(device=self.device, precision=self.precision)
                self.backend = "python_api"
                self.available = True
                self.init_message = "Using build_predictor()"
                return

            if hasattr(module, "predict"):
                self._predict_fn = getattr(module, "predict")
                self.backend = "python_api_fn"
                self.available = True
                self.init_message = "Using predict() function"
                return

            raise RuntimeError("OpenWorldSAM module imported but no supported API found.")
        except Exception as exc:
            # Fallback to official demo API path (referring segmentation), which accepts free-form prompts.
            try:
                self._init_demo_backend()
                return
            except Exception as demo_exc:
                details = f"generic_api_error={exc}; demo_api_error={demo_exc}"
                self.available = False
                self.backend = "unavailable"
                self.init_message = f"Failed to initialize OpenWorldSAM backend: {details}"
                return

            self.available = False
            self.backend = "unavailable"
            self.init_message = f"Failed to initialize OpenWorldSAM backend: {exc}"

    def _cache_key(self, image_rgb: np.ndarray, prompt: str) -> str:
        payload = {
            "prompt": prompt,
            "backend": self.backend,
            "device": self.device,
            "precision": self.precision,
            "shape": list(image_rgb.shape),
            "digest": hash_text(str(image_rgb[:16, :16].tolist())),
        }
        return hash_text(json.dumps(payload, sort_keys=True))

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.npz"

    def _load_cache(self, key: str, prompt: str) -> list[OWMaskPrediction] | None:
        p = self._cache_path(key)
        if not p.exists():
            return None
        data = np.load(p, allow_pickle=True)
        masks = data["masks"].astype(np.uint8)
        scores = data["scores"].astype(np.float32)
        out: list[OWMaskPrediction] = []
        for i in range(masks.shape[0]):
            out.append(OWMaskPrediction(mask=masks[i], score=float(scores[i]), prompt=prompt, info={"cache": True}))
        return out

    def _save_cache(self, key: str, preds: list[OWMaskPrediction]) -> None:
        if not preds:
            return
        masks = np.stack([(p.mask > 0).astype(np.uint8) for p in preds], axis=0)
        scores = np.array([p.score for p in preds], dtype=np.float32)
        np.savez_compressed(self._cache_path(key), masks=masks, scores=scores)

    @staticmethod
    def _ensure_binary(mask: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
        m = mask
        if m.ndim == 3:
            m = m[..., 0]
        if m.dtype != np.uint8:
            m = (m > 0.5).astype(np.uint8)
        else:
            m = (m > 127).astype(np.uint8) if m.max() > 1 else (m > 0).astype(np.uint8)

        if m.shape != target_hw:
            m = cv2.resize(m.astype(np.uint8), (target_hw[1], target_hw[0]), interpolation=cv2.INTER_NEAREST)
            m = (m > 0).astype(np.uint8)
        return m

    def _run_command_backend(self, image_rgb: np.ndarray, prompt: str) -> list[OWMaskPrediction]:
        with tempfile.TemporaryDirectory(prefix="ow_cmd_") as td:
            td_path = Path(td)
            image_path = td_path / "image.png"
            output_dir = td_path / "out"
            output_mask = td_path / "mask.png"
            ensure_dir(output_dir)
            write_rgb(image_path, image_rgb)

            cmd = self.infer_cmd_template.format(
                image=str(image_path),
                prompt=prompt,
                output_dir=str(output_dir),
                output_mask=str(output_mask),
            )
            proc = subprocess.run(
                cmd if isinstance(cmd, str) else " ".join(cmd),
                shell=True,
                capture_output=True,
                text=True,
                timeout=self.command_timeout_sec,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    "OpenWorldSAM command failed. "
                    f"cmd={cmd}\nstdout={proc.stdout[-500:]}\nstderr={proc.stderr[-500:]}"
                )

            mask_paths = sorted(output_dir.glob("*.png"))
            if output_mask.exists() and output_mask not in mask_paths:
                mask_paths.append(output_mask)

            if not mask_paths:
                raise RuntimeError(
                    "OpenWorldSAM command produced no mask PNG outputs. "
                    "Ensure infer_cmd_template writes masks to {output_dir} or {output_mask}."
                )

            preds: list[OWMaskPrediction] = []
            for mp in mask_paths:
                m = read_mask_binary(mp)
                m = self._ensure_binary(m, image_rgb.shape[:2])
                score = float(m.mean())
                preds.append(OWMaskPrediction(mask=m, score=score, prompt=prompt, info={"path": str(mp)}))
            preds.sort(key=lambda x: x.score, reverse=True)
            return preds

    def _parse_python_output(self, out: Any, target_hw: tuple[int, int], prompt: str) -> list[OWMaskPrediction]:
        masks: list[np.ndarray] = []
        scores: list[float] = []

        # expected dict-style output
        if isinstance(out, dict):
            if "masks" in out:
                m = out["masks"]
                if isinstance(m, np.ndarray):
                    if m.ndim == 2:
                        masks = [m]
                    elif m.ndim == 3:
                        masks = [m[i] for i in range(m.shape[0])]
                elif isinstance(m, list):
                    masks = [np.asarray(x) for x in m]
            if "scores" in out:
                s = out["scores"]
                if isinstance(s, (list, tuple, np.ndarray)):
                    scores = [float(x) for x in s]

        elif isinstance(out, tuple) and len(out) >= 1:
            m = out[0]
            if isinstance(m, np.ndarray):
                masks = [m] if m.ndim == 2 else [m[i] for i in range(m.shape[0])]
            elif isinstance(m, list):
                masks = [np.asarray(x) for x in m]
            if len(out) > 1:
                s = out[1]
                if isinstance(s, (list, tuple, np.ndarray)):
                    scores = [float(x) for x in s]

        elif isinstance(out, np.ndarray):
            masks = [out] if out.ndim == 2 else [out[i] for i in range(out.shape[0])]

        # torch tensor support
        if not masks and "torch" in str(type(out)):
            try:
                import torch

                if isinstance(out, torch.Tensor):
                    arr = out.detach().cpu().numpy()
                    masks = [arr] if arr.ndim == 2 else [arr[i] for i in range(arr.shape[0])]
            except Exception:
                pass

        if not masks:
            raise RuntimeError("OpenWorldSAM python backend returned unsupported output format")

        preds: list[OWMaskPrediction] = []
        for i, m in enumerate(masks):
            mm = self._ensure_binary(np.asarray(m), target_hw)
            sc = scores[i] if i < len(scores) else float(mm.mean())
            preds.append(OWMaskPrediction(mask=mm, score=float(sc), prompt=prompt, info={"idx": i}))
        preds.sort(key=lambda x: x.score, reverse=True)
        return preds

    def _run_python_backend(self, image_rgb: np.ndarray, prompt: str) -> list[OWMaskPrediction]:
        if self.backend == "owsam_demo_referring":
            import torch

            if self._ow_demo_utils is None or self._ow_model is None or self._ow_cfg is None:
                raise RuntimeError("Demo backend is not initialized")

            image_for_model = image_rgb
            if str(self._ow_cfg.INPUT.FORMAT).upper() == "BGR":
                image_for_model = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            # Augmentations (e.g., flips) can create negative strides; force contiguous memory.
            image_for_model = np.ascontiguousarray(image_for_model)

            sam_tensor = self._ow_demo_utils.sam_preprocess(image_for_model)
            beit_tensor = self._ow_demo_utils.beit3_preprocess(image_for_model)
            h, w = image_for_model.shape[:2]
            inputs = self._ow_demo_utils.build_inference_inputs(
                sam_tensor=sam_tensor,
                beit_tensor=beit_tensor,
                height=h,
                width=w,
                prompts=[prompt],
                unique_categories=[0],
            )

            with torch.no_grad():
                outputs = self._ow_model(inputs)[0]

            masks = outputs.get("grounding_mask")
            scores = outputs.get("grounding_scores")
            if masks is None:
                return []

            if torch.is_tensor(masks):
                masks_np = masks.detach().float().cpu().numpy()
            else:
                masks_np = np.asarray(masks)

            if masks_np.ndim == 2:
                masks_np = masks_np[None, ...]
            elif masks_np.ndim == 4 and masks_np.shape[1] == 1:
                masks_np = masks_np[:, 0, ...]

            score_vals: list[float] = []
            if scores is not None:
                if torch.is_tensor(scores):
                    score_vals = scores.detach().float().cpu().view(-1).tolist()
                else:
                    score_vals = np.asarray(scores).reshape(-1).astype(float).tolist()

            preds: list[OWMaskPrediction] = []
            for i in range(masks_np.shape[0]):
                mm = self._ensure_binary(np.asarray(masks_np[i]), image_rgb.shape[:2])
                sc = score_vals[i] if i < len(score_vals) else float(mm.mean())
                preds.append(OWMaskPrediction(mask=mm, score=float(sc), prompt=prompt, info={"idx": i}))
            preds.sort(key=lambda x: x.score, reverse=True)
            return preds

        if self.backend == "python_api":
            # Try several likely method names.
            for fn_name in ["predict", "segment", "infer"]:
                if hasattr(self._predictor, fn_name):
                    fn = getattr(self._predictor, fn_name)
                    out = fn(image_rgb, prompt)
                    return self._parse_python_output(out, image_rgb.shape[:2], prompt)
            raise RuntimeError("OpenWorldSAM predictor object has no supported method (predict/segment/infer)")

        if self.backend == "python_api_fn":
            out = self._predict_fn(image_rgb, prompt)
            return self._parse_python_output(out, image_rgb.shape[:2], prompt)

        raise RuntimeError(f"Unsupported python backend state: {self.backend}")

    def segment(
        self,
        image_rgb: np.ndarray,
        prompt: str,
        max_instances: int = 3,
        use_cache: bool = True,
    ) -> list[OWMaskPrediction]:
        if not self.available:
            raise RuntimeError(
                "OpenWorldSAM backend unavailable. "
                f"Details: {self.init_message}. "
                "Set openworldsam.repo_submodule_or_path and/or infer_cmd_template in config."
            )

        key = self._cache_key(image_rgb, prompt)
        if use_cache:
            cached = self._load_cache(key, prompt=prompt)
            if cached is not None:
                return cached[:max_instances]

        if self.backend == "command":
            preds = self._run_command_backend(image_rgb, prompt)
        else:
            preds = self._run_python_backend(image_rgb, prompt)

        preds = preds[:max_instances]
        if use_cache:
            self._save_cache(key, preds)
        return preds
