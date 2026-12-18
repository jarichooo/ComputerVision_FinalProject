"""Split-screen Robot Perception HUD visualizer (SegFormer-B0 Floor Segmentation + optional YOLOv8n)."""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from avoidance import AvoidanceDecision
from config import VisionConfig
from models.yolo_model import Detection


def _clearance_color(free_ratio: float, danger_th: float, caution_th: float) -> tuple[int, int, int]:
    """Green = plenty of safe floor, Orange = tight, Red = blocked."""
    if free_ratio < danger_th:
        return (45, 55, 240)     # Red (BGR)
    if free_ratio < caution_th:
        return (0, 175, 255)     # Orange
    return (80, 215, 95)         # Green


def render_hud(
    frame_bgr: np.ndarray,
    floor_prob_map: np.ndarray,
    detections: List[Detection],
    decision: AvoidanceDecision,
    cfg: VisionConfig,
    fps: float,
    latency_ms: float,
    device_label: str,
    mode: str,
) -> np.ndarray:
    """Create a side-by-side robot perception view:
    [Left: Camera + Green Safe Floor / Red Obstacle Overlay + Steering Arrow (+ optional YOLO)]
    [Right: SegFormer-B0 Floor Probability Mask + L/C/R/Bumper Clearance Bars]
    """
    h, w = frame_bgr.shape[:2]
    if floor_prob_map.shape[0] != h or floor_prob_map.shape[1] != w:
        prob_resized = cv2.resize(floor_prob_map, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        prob_resized = floor_prob_map

    floor_bin = prob_resized >= cfg.floor_prob_threshold

    # --- Left Panel: Translucent Floor/Obstacle Perception Overlay ---
    overlay = np.zeros_like(frame_bgr)
    overlay[floor_bin] = (40, 200, 50)    # Green = safe drivable floor
    overlay[~floor_bin] = (35, 35, 210)   # Red = obstacle / non-floor
    left_panel = cv2.addWeighted(frame_bgr, 0.65, overlay, 0.35, 0.0)

    # Optional YOLO bounding boxes on left panel
    caution_set = {c.strip().lower() for c in cfg.caution_classes if c.strip()}
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        is_caution = det.label.lower() in caution_set
        color = (0, 225, 255) if is_caution else (255, 195, 60)
        cv2.rectangle(left_panel, (x1, y1), (x2, y2), color, 2)
        tag = f"{det.label} {det.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        ty = max(th + 4, y1 - 4)
        cv2.rectangle(left_panel, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), color, -1)
        cv2.putText(left_panel, tag, (x1 + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (15, 15, 15), 1, cv2.LINE_AA)

    # --- Right Panel: Pure Floor Probability Heatmap (Bright = Safe Floor, Dark = Obstacle) ---
    prob_u8 = np.clip(prob_resized * 255.0, 0, 255).astype(np.uint8)
    right_panel = cv2.applyColorMap(prob_u8, cv2.COLORMAP_VIRIDIS)

    # Draw ROI zones & Front Bumper Danger Strip on both panels
    roi_y = max(0, min(h - 1, int(round(h * cfg.roi_top_ratio))))
    danger_y = max(roi_y, min(h - 1, int(round(h * cfg.danger_top_ratio))))
    c1 = w // 3
    c2 = (2 * w) // 3
    dx0 = w // 4
    dx1 = (3 * w) // 4

    for panel in (left_panel, right_panel):
        cv2.line(panel, (0, roi_y), (w, roi_y), (255, 255, 0), 1)
        cv2.line(panel, (c1, roi_y), (c1, h), (255, 255, 0), 1)
        cv2.line(panel, (c2, roi_y), (c2, h), (255, 255, 0), 1)
        cv2.rectangle(panel, (dx0, danger_y), (dx1, h - 1), (0, 165, 255), 2)

    # Steering arrow on left panel from bottom-center
    origin = (w // 2, h - 14)
    if decision.action == "STOP":
        cv2.circle(left_panel, origin, 9, (45, 55, 245), -1)
    elif decision.action.startswith("REVERSE"):
        tip_x = origin[0] + int(decision.steer * 55)
        tip_y = min(h - 4, origin[1] + 10)
        cv2.arrowedLine(left_panel, (origin[0], origin[1] - 32), (tip_x, tip_y), (45, 55, 245), 3, tipLength=0.35)
    elif decision.action.startswith("TURN_"):
        tip_x = origin[0] + int(decision.steer * 68)
        tip_y = origin[1] - 10
        cv2.arrowedLine(left_panel, origin, (tip_x, tip_y), (0, 175, 255), 3, tipLength=0.35)
    else:
        tip_x = origin[0] + int(decision.steer * 80)
        tip_y = origin[1] - int(max(0.28, decision.throttle) * 85)
        cv2.arrowedLine(left_panel, origin, (tip_x, tip_y), (0, 255, 255), 3, tipLength=0.35)

    # Clearance bars along bottom of right panel (L, C, R, Bumper)
    bar_max_h = 34
    bars = [
        ("L", 6, c1 - 4, decision.free_left),
        ("C", c1 + 4, c2 - 4, decision.free_center),
        ("R", c2 + 4, w - 6, decision.free_right),
    ]
    for name, bx1, bx2, val in bars:
        col = _clearance_color(val, cfg.danger_stop_threshold, cfg.center_caution_threshold)
        bar_h = int(np.clip(val, 0.0, 1.0) * bar_max_h)
        cv2.rectangle(right_panel, (bx1, h - 6 - bar_max_h), (bx2, h - 6), (20, 24, 34), -1)
        cv2.rectangle(right_panel, (bx1, h - 6 - bar_h), (bx2, h - 6), col, -1)
        cx = (bx1 + bx2) // 2
        cv2.putText(
            right_panel,
            f"{name}:{int(round(val * 100))}%",
            (max(4, cx - 22), h - 10 - bar_max_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Panel Headers
    cv2.rectangle(left_panel, (0, 0), (w, 22), (15, 23, 42), -1)
    left_title = "Robot View (Green=Floor, Red=Obstacle)"
    if cfg.enable_yolo:
        left_title += " + YOLO"
    cv2.putText(left_panel, left_title[:44], (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (226, 232, 240), 1, cv2.LINE_AA)

    cv2.rectangle(right_panel, (0, 0), (w, 22), (15, 23, 42), -1)
    cv2.putText(
        right_panel,
        f"SegFormer-B0 Mask | Bumper: {int(round(decision.free_danger * 100))}%",
        (8, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )

    combined = np.hstack([left_panel, right_panel])

    # Status Footer
    footer_h = 48
    footer = np.full((footer_h, combined.shape[1], 3), (15, 23, 42), dtype=np.uint8)

    if decision.action == "FORWARD":
        action_col = (80, 225, 105)
    elif decision.action.startswith(("VEER_", "TURN_")):
        action_col = (0, 190, 255)
    else:
        action_col = (60, 75, 245)

    top_line = (
        f"[{mode.upper()}] {decision.action}  |  "
        f"PWM L:{decision.left_pwm:+d}  R:{decision.right_pwm:+d}  |  "
        f"Steer:{decision.steer:+.2f}"
    )
    if decision.caution_active:
        top_line += "  |  CAUTION"

    bot_line = f"FPS: {fps:.1f}  |  Infer: {latency_ms:.0f} ms  |  {device_label}  |  {decision.reason}"

    cv2.putText(footer, top_line, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, action_col, 1, cv2.LINE_AA)
    cv2.putText(footer, bot_line, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (190, 200, 215), 1, cv2.LINE_AA)

    return np.vstack([combined, footer])
