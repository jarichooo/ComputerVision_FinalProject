"""Floor-segmentation obstacle avoidance controller.

Converts the SegFormer-B0 binary/probability floor mask (higher = safe drivable floor,
lower = obstacle) into explicit robot instructions (FORWARD, VEER_LEFT, VEER_RIGHT,
TURN_LEFT, TURN_RIGHT, REVERSE_LEFT, REVERSE_RIGHT, STOP) and DRV8833 differential PWM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from config import VisionConfig
from models.yolo_model import Detection


@dataclass
class AvoidanceDecision:
    action: str          # FORWARD, VEER_LEFT, VEER_RIGHT, TURN_LEFT, TURN_RIGHT, REVERSE_LEFT, REVERSE_RIGHT, STOP
    left_pwm: int        # -255..255
    right_pwm: int       # -255..255
    throttle: float      # -1.0..1.0
    steer: float         # -1.0..+1.0 (- = left, + = right)
    free_left: float     # 0.0..1.0 fraction of open floor in lower-left zone
    free_center: float   # 0.0..1.0 fraction of open floor in lower-center zone
    free_right: float    # 0.0..1.0 fraction of open floor in lower-right zone
    free_danger: float   # 0.0..1.0 fraction of open floor in front-bumper strip
    caution_active: bool
    reason: str

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "left_pwm": self.left_pwm,
            "right_pwm": self.right_pwm,
            "throttle": round(self.throttle, 3),
            "steer": round(self.steer, 3),
            "clearance": {
                "left": round(self.free_left, 3),
                "center": round(self.free_center, 3),
                "right": round(self.free_right, 3),
                "danger": round(self.free_danger, 3),
            },
            "caution_active": self.caution_active,
            "reason": self.reason,
        }


class FloorAvoidanceController:
    """Computes continuous steering + reverse/pivot maneuvers from a floor probability map."""

    def __init__(self, config: VisionConfig) -> None:
        self.cfg = config
        self._last_turn_right: bool = True  # Sticky turn preference to prevent oscillation

    def reset(self) -> None:
        self._last_turn_right = True

    def decide(
        self,
        floor_prob_map: np.ndarray,
        detections: Optional[List[Detection]] = None,
    ) -> AvoidanceDecision:
        arr = np.asarray(floor_prob_map, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D floor probability map [H, W], got {arr.shape}")
        if arr.size == 0:
            raise ValueError("Floor probability map must not be empty")
        if arr.max() > 1.0:
            arr = arr / 255.0

        h, w = arr.shape
        floor_bin = arr >= self.cfg.floor_prob_threshold

        roi_y0 = max(0, min(h - 1, int(round(h * self.cfg.roi_top_ratio))))
        danger_y0 = max(roi_y0, min(h - 1, int(round(h * self.cfg.danger_top_ratio))))

        c1 = w // 3
        c2 = (2 * w) // 3
        roi = floor_bin[roi_y0:h, :]
        free_left = float(roi[:, :c1].mean()) if c1 > 0 else 0.0
        free_center = float(roi[:, c1:c2].mean()) if c2 > c1 else 0.0
        free_right = float(roi[:, c2:].mean()) if w > c2 else 0.0

        dx0 = w // 4
        dx1 = max(dx0 + 1, (3 * w) // 4)
        danger_strip = floor_bin[danger_y0:h, dx0:dx1]
        free_danger = float(danger_strip.mean())

        # Optional YOLO caution check (closeness = 1 - floor_prob inside bbox)
        caution_active = False
        caution_label = ""
        caution_set = {c.strip().lower() for c in self.cfg.caution_classes if c.strip()}
        if detections and caution_set:
            for det in detections:
                if det.label.lower() in caution_set and det.closeness >= 0.45:
                    caution_active = True
                    caution_label = det.label
                    break

        speed_mult = self.cfg.person_slowdown_factor if caution_active else 1.0

        # Update sticky turn direction only when there is a meaningful left/right difference
        if abs(free_right - free_left) > 0.06:
            self._last_turn_right = free_right >= free_left
        turn_right = self._last_turn_right

        all_blocked = (
            free_center < self.cfg.danger_stop_threshold
            and max(free_left, free_right) < self.cfg.danger_stop_threshold
        )

        # 1. Critically blocked right at the bumper OR boxed-in on all sides -> REVERSE & turn away
        if free_danger < self.cfg.reverse_threshold or (all_blocked and free_danger < self.cfg.danger_stop_threshold):
            rev_pwm = int(self.cfg.reverse_speed * speed_mult)
            steer = 0.7 if turn_right else -0.7
            throttle = -0.6
            if turn_right:
                # Right side is more open -> back up while swinging nose toward right
                return AvoidanceDecision(
                    action="REVERSE_RIGHT",
                    left_pwm=-int(rev_pwm * 0.40),
                    right_pwm=-rev_pwm,
                    throttle=throttle,
                    steer=steer,
                    free_left=free_left,
                    free_center=free_center,
                    free_right=free_right,
                    free_danger=free_danger,
                    caution_active=caution_active,
                    reason="Bumper critically blocked / boxed in -> reversing right",
                )
            return AvoidanceDecision(
                action="REVERSE_LEFT",
                left_pwm=-rev_pwm,
                right_pwm=-int(rev_pwm * 0.40),
                throttle=throttle,
                steer=steer,
                free_left=free_left,
                free_center=free_center,
                free_right=free_right,
                free_danger=free_danger,
                caution_active=caution_active,
                reason="Bumper critically blocked / boxed in -> reversing left",
            )

        # 2. Imminent obstacle in bumper strip or dead-end ahead -> Pivot in place toward open side
        if free_danger < self.cfg.danger_stop_threshold or all_blocked:
            turn_pwm = int(self.cfg.turn_speed * speed_mult)
            if turn_right:
                return AvoidanceDecision(
                    action="TURN_RIGHT",
                    left_pwm=turn_pwm,
                    right_pwm=-turn_pwm,
                    throttle=0.0,
                    steer=0.85,
                    free_left=free_left,
                    free_center=free_center,
                    free_right=free_right,
                    free_danger=free_danger,
                    caution_active=caution_active,
                    reason="Front bumper blocked -> pivoting right toward open floor",
                )
            return AvoidanceDecision(
                action="TURN_LEFT",
                left_pwm=-turn_pwm,
                right_pwm=turn_pwm,
                throttle=0.0,
                steer=-0.85,
                free_left=free_left,
                free_center=free_center,
                free_right=free_right,
                free_danger=free_danger,
                caution_active=caution_active,
                reason="Front bumper blocked -> pivoting left toward open floor",
            )

        # 3. Continuous proportional avoidance while moving forward (from floor_seg/steering.py)
        steer = self.cfg.kp_steer * (free_right - free_left)
        if free_center < self.cfg.center_caution_threshold:
            urgency = (self.cfg.center_caution_threshold - free_center) / max(
                self.cfg.center_caution_threshold, 1e-6
            )
            direction = 1.0 if turn_right else -1.0
            steer += direction * 0.55 * urgency

        steer = float(np.clip(steer, -1.0, 1.0))

        clearance_scale = float(np.clip(free_center, 0.0, 1.0))
        turn_slowdown = 1.0 - 0.35 * abs(steer)
        throttle = self.cfg.min_throttle + (
            self.cfg.max_throttle - self.cfg.min_throttle
        ) * clearance_scale * turn_slowdown
        throttle = float(np.clip(throttle, self.cfg.min_throttle, self.cfg.max_throttle))

        # Differential drive mixing: positive steer (right) -> left wheel faster than right wheel
        left_wheel = float(np.clip(throttle + steer, -1.0, 1.0))
        right_wheel = float(np.clip(throttle - steer, -1.0, 1.0))

        max_pwm = float(self.cfg.base_speed) * speed_mult
        left_pwm = int(round(left_wheel * max_pwm))
        right_pwm = int(round(right_wheel * max_pwm))

        if steer <= -0.18:
            action = "VEER_LEFT"
            reason = "More open floor on left -> veering left"
        elif steer >= 0.18:
            action = "VEER_RIGHT"
            reason = "More open floor on right -> veering right"
        else:
            action = "FORWARD"
            reason = f"Floor clear (caution: {caution_label} nearby)" if caution_active else "Floor clear ahead"

        return AvoidanceDecision(
            action=action,
            left_pwm=max(-255, min(255, left_pwm)),
            right_pwm=max(-255, min(255, right_pwm)),
            throttle=throttle,
            steer=steer,
            free_left=free_left,
            free_center=free_center,
            free_right=free_right,
            free_danger=free_danger,
            caution_active=caution_active,
            reason=reason,
        )
