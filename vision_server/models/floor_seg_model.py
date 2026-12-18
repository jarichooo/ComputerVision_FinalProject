"""SegFormer-B0 ONNX floor segmentation wrapper (from thebaynal/esp32-floor-obstacle-avoidance).

Uses the exact same deterministic BGR -> RGB -> Resize(384x288) -> ImageNet normalization
pipeline used during training so there is zero train/serve preprocessing skew.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

IMAGENET_MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)

_VISION_SERVER_DIR = Path(__file__).resolve().parent.parent


def resolve_onnx_path(model_path: str | Path) -> Path:
    p = Path(str(model_path).strip())
    if p.is_file():
        return p
    if not p.is_absolute():
        candidate = _VISION_SERVER_DIR / p
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Floor segmentation ONNX model not found: '{model_path}'. "
        "Expected vision_server/weights/floor_seg_b0.onnx (from thebaynal/esp32-floor-obstacle-avoidance)."
    )


def preprocess_bgr_to_tensor(bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Deterministic BGR -> NCHW float32 ImageNet-normalized array matching training."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[1] != width or rgb.shape[0] != height:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)

    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw, dtype=np.float32)


class OnnxFloorSegmenter:
    """Runs exported SegFormer-B0 ONNX model on CUDA or CPU with optional EMA smoothing."""

    def __init__(
        self,
        onnx_path: str | Path = "weights/floor_seg_b0.onnx",
        device: str = "auto",
        ema_alpha: float = 0.45,
    ) -> None:
        self.onnx_path = resolve_onnx_path(onnx_path)
        self.display_name = self.onnx_path.name
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))

        prefer_cuda = (device or "auto").lower() != "cpu"
        if prefer_cuda and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass

        available = ort.get_available_providers()
        providers: list[str] = []
        if prefer_cuda and "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=providers,
        )
        self.active_provider = self.session.get_providers()[0]

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name
        # Expected shape: [1, 3, H, W] (default 288x384)
        self.input_height = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 288
        self.input_width = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 384

        self._ema_prob: Optional[np.ndarray] = None

    @property
    def device_label(self) -> str:
        if "CUDA" in self.active_provider:
            return "ONNX CUDA"
        return "ONNX CPU"

    def reset_smoothing(self) -> None:
        self._ema_prob = None

    def predict(
        self,
        frame_bgr: np.ndarray,
        smooth: bool = True,
        ema_alpha: Optional[float] = None,
    ) -> Tuple[np.ndarray, float]:
        """Run floor segmentation on a BGR frame.

        Returns:
            prob_map: float32 [H_frame, W_frame] floor probability in [0.0, 1.0]
                      (higher = safer drivable floor, lower = obstacle)
            infer_ms: ONNX forward pass latency in milliseconds
        """
        h, w = frame_bgr.shape[:2]
        chw = preprocess_bgr_to_tensor(frame_bgr, self.input_width, self.input_height)
        batch = chw[None, ...]

        t0 = time.perf_counter()
        out = self.session.run([self.output_name], {self.input_name: batch})[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        prob = np.asarray(out[0, 0], dtype=np.float32)
        alpha = self.ema_alpha if ema_alpha is None else float(np.clip(ema_alpha, 0.05, 1.0))

        if smooth and 0.0 < alpha < 1.0:
            if self._ema_prob is None or self._ema_prob.shape != prob.shape:
                self._ema_prob = prob.copy()
            else:
                self._ema_prob = alpha * prob + (1.0 - alpha) * self._ema_prob
            prob_out = self._ema_prob
        else:
            prob_out = prob

        if prob_out.shape[0] != h or prob_out.shape[1] != w:
            prob_resized = cv2.resize(prob_out, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            prob_resized = prob_out

        return np.clip(prob_resized, 0.0, 1.0).astype(np.float32), infer_ms
