"""Depth Anything V2 Small wrapper with automatic GPU (CUDA FP16) / CPU support."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def resolve_device(requested: str = "auto") -> torch.device:
    req = (requested or "auto").lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


class DepthAnythingEstimator:
    """Runs Depth Anything V2 Small and outputs a relative closeness map (higher = closer)."""

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: str = "auto",
        use_fp16: bool = True,
    ) -> None:
        self.model_id = model_id
        self.device = resolve_device(device)
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")

        self.processor = AutoImageProcessor.from_pretrained(model_id)
        dtype = torch.float16 if self.use_fp16 else torch.float32
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, frame_bgr: np.ndarray, depth_scale_max: float = 28.0) -> tuple[np.ndarray, np.ndarray]:
        """Estimate relative inverse depth for a BGR OpenCV frame.

        Returns:
            raw_depth: float32 (H, W) raw model disparity output (higher = closer)
            closeness: float32 (H, W) clamped to [0.0, 1.0] where 1.0 = very close obstacle
        """
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)

        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        if self.use_fp16:
            inputs = {k: (v.half() if v.is_floating_point() else v) for k, v in inputs.items()}

        outputs = self.model(**inputs)
        predicted = outputs.predicted_depth  # (1, H', W')

        resized = F.interpolate(
            predicted.unsqueeze(1).float(),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0).squeeze(0)

        raw_depth = resized.detach().cpu().numpy().astype(np.float32)
        scale = max(float(depth_scale_max), 1e-3)
        closeness = np.clip(raw_depth / scale, 0.0, 1.0).astype(np.float32)
        return raw_depth, closeness
