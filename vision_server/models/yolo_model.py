"""YOLOv8n object detector wrapper fused with depth map proximity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional

import numpy as np

_VISION_SERVER_DIR = Path(__file__).resolve().parent.parent
_STOCK_MODEL_RE = re.compile(r"^(yolo|rtdetr|sam|fastsam|world)[a-z0-9_.-]*\.(pt|yaml)$", re.IGNORECASE)


def _validate_model_source(model_name: str) -> str:
    """Validate/resolve model path; fail fast with a clear error for missing custom weights."""
    cleaned = (model_name or "").strip()
    if not cleaned:
        raise ValueError("yolo_model_name must not be empty")

    p = Path(cleaned)
    if p.is_file():
        return cleaned

    looks_like_local_path = (
        p.is_absolute()
        or "/" in cleaned
        or "\\" in cleaned
        or cleaned.startswith(".")
    )
    is_custom_or_local = looks_like_local_path or not _STOCK_MODEL_RE.match(p.name)

    if is_custom_or_local:
        # Also check relative to vision_server/ so running from repo root resolves weights/best.pt cleanly
        if not p.is_absolute():
            server_rel = _VISION_SERVER_DIR / p
            if server_rel.is_file():
                return str(server_rel)
        raise FileNotFoundError(
            f"Custom YOLO weights file not found: '{cleaned}'. "
            "Export best.pt from Google Colab and place it at vision_server/weights/best.pt "
            "(or pass the full path via --yolo-weights)."
        )
    return cleaned


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    closeness: float = 0.0           # Fused closeness [0.0..1.0] from Depth Anything V2

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "bbox": list(self.bbox),
            "closeness": round(self.closeness, 3),
        }


class YoloDetector:
    """Runs YOLOv8n (stock or custom transfer-learned) on GPU/CPU and fuses with depth closeness."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        device: str = "auto",
        conf: float = 0.40,
        use_fp16: bool = True,
        imgsz: int = 320,
    ) -> None:
        self.model_name = _validate_model_source(model_name)
        self.display_name = Path(self.model_name).name
        self.conf = float(np.clip(conf, 0.05, 0.95))
        self.imgsz = max(64, int(imgsz))

        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Optional YOLO overlay requires 'ultralytics' and 'torch'. "
                "Install them with: pip install ultralytics"
            ) from exc

        try:
            from ultralytics.cfg import DEFAULT_CFG_DICT
            self._supports_quantize = "quantize" in DEFAULT_CFG_DICT
        except Exception:
            self._supports_quantize = False

        req = (device or "auto").lower()
        if req == "auto":
            self.device = "0" if torch.cuda.is_available() else "cpu"
        elif req == "cuda":
            self.device = "0"
        else:
            self.device = req

        self.half = bool(use_fp16 and self.device != "cpu")
        self.model = YOLO(self.model_name)

    @property
    def class_names(self) -> Dict[int, str]:
        names = getattr(self.model, "names", {})
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, (list, tuple)):
            return {i: str(v) for i, v in enumerate(names)}
        return {}

    def detect(
        self,
        frame_bgr: np.ndarray,
        closeness_map: Optional[np.ndarray] = None,
    ) -> List[Detection]:
        predict_kwargs = {
            "source": frame_bgr,
            "conf": self.conf,
            "device": self.device,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.half:
            if getattr(self, "_supports_quantize", False):
                predict_kwargs["quantize"] = 16
            else:
                predict_kwargs["half"] = True

        results = self.model.predict(**predict_kwargs)

        detections: List[Detection] = []
        if not results:
            return detections

        res = results[0]
        names = res.names
        h, w = frame_bgr.shape[:2]

        if res.boxes is None:
            return detections

        for box in res.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            x1 = int(np.clip(xyxy[0], 0, w - 1))
            y1 = int(np.clip(xyxy[1], 0, h - 1))
            x2 = int(np.clip(xyxy[2], 0, w - 1))
            y2 = int(np.clip(xyxy[3], 0, h - 1))
            cls_id = int(box.cls[0].item())
            conf_val = float(box.conf[0].item())
            label = str(names.get(cls_id, cls_id))

            box_closeness = 0.0
            if closeness_map is not None and x2 > x1 and y2 > y1:
                patch = closeness_map[y1:y2, x1:x2]
                if patch.size > 0:
                    # 75th percentile inside box ignores background corners around the object
                    box_closeness = float(np.percentile(patch, 75))

            detections.append(
                Detection(
                    label=label,
                    confidence=conf_val,
                    bbox=(x1, y1, x2, y2),
                    closeness=box_closeness,
                )
            )

        return detections
