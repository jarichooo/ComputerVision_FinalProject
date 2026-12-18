"""Floor-segmentation obstacle avoidance controller with maneuver commitment & anti-stall torque.

Converts the SegFormer-B0 floor probability map (higher = safe drivable floor,
lower = obstacle) into smooth, decisive robot instructions (FORWARD, VEER_LEFT,
VEER_RIGHT, TURN_LEFT, TURN_RIGHT, REVERSE_LEFT, REVERSE_RIGHT, STOP) and
high-torque DRV8833 PWM that will not chatter or stall 4WD TT gear motors.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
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


def _apply_stiction_floor(pwm: int, min_pwm: int) -> int:
    """Lift non-zero motor PWM above the TT gear-motor stiction deadband."""
    if pwm == 0:
        return 0
    floor = max(0, min(255, int(min_pwm)))
    if abs(pwm) < floor:
        return floor if pwm > 0 else -floor
    return max(-255, min(255, int(pwm)))


class FloorAvoidanceController:
    """Computes decisive steering + reverse/pivot maneuvers with minimum hold timers."""

    def __init__(self, config: VisionConfig) -> None:
        self.cfg = config
        self._last_turn_right: bool = True  # Sticky turn preference to prevent left/right oscillation
        self._held_action: Optional[str] = None
        self._held_pwm: tuple[int, int] = (0, 0)
        self._held_throttle: float = 0.0
        self._held_steer: float = 0.0
        self._held_reason: str = ""
        self._hold_until: float = 0.0

    def reset(self) -> None:
        self._last_turn_right = True
        self._held_action = None
        self._held_pwm = (0, 0)
        self._held_throttle = 0.0
        self._held_steer = 0.0
        self._held_reason = ""
        self._hold_until = 0.0

    def _commit(self, decision: AvoidanceDecision, now: float) -> AvoidanceDecision:
        if decision.action.startswith("REVERSE"):
            hold = max(0.0, float(self.cfg.reverse_hold_sec))
        elif decision.action.startswith("TURN_"):
            hold = max(0.0, float(self.cfg.turn_hold_sec))
        elif decision.action in ("FORWARD", "VEER_LEFT", "VEER_RIGHT"):
            hold = max(0.0, float(self.cfg.forward_hold_sec))
        else:
            hold = 0.0

        self._held_action = decision.action
        self._held_pwm = (decision.left_pwm, decision.right_pwm)
        self._held_throttle = decision.throttle
        self._held_steer = decision.steer
        self._held_reason = decision.reason
        self._hold_until = now + hold
        return decision

    def _raw_decide(
        self,
        free_left: float,
        free_center: float,
        free_right: float,
        free_danger: float,
        caution_active: bool,
        caution_label: str,
    ) -> AvoidanceDecision:
        speed_mult = self.cfg.person_slowdown_factor if caution_active else 1.0
        min_pwm = self.cfg.min_motor_pwm

        # Update sticky turn direction only when there is a clear left/right margin
        if abs(free_right - free_left) > 0.07:
            self._last_turn_right = free_right >= free_left
        turn_right = self._last_turn_right

        all_blocked = (
            free_center < self.cfg.danger_stop_threshold
            and max(free_left, free_right) < self.cfg.danger_stop_threshold
        )

        # 1. Critically blocked right at the bumper OR boxed-in on all sides -> REVERSE & turn away
        if free_danger < self.cfg.reverse_threshold or (all_blocked and free_danger < self.cfg.danger_stop_threshold):
            rev_fast = _apply_stiction_floor(-int(round(self.cfg.reverse_speed * speed_mult)), min_pwm)
            rev_slow = _apply_stiction_floor(-int(round(self.cfg.reverse_speed * 0.72 * speed_mult)), min_pwm)
            if turn_right:
                return AvoidanceDecision(
                    action="REVERSE_RIGHT",
                    left_pwm=rev_slow,
                    right_pwm=rev_fast,
                    throttle=-0.7,
                    steer=0.7,
                    free_left=free_left,
                    free_center=free_center,
                    free_right=free_right,
                    free_danger=free_danger,
                    caution_active=caution_active,
                    reason="Bumper critically blocked / boxed in -> reversing right",
                )
            return AvoidanceDecision(
                action="REVERSE_LEFT",
                left_pwm=rev_fast,
                right_pwm=rev_slow,
                throttle=-0.7,
                steer=-0.7,
                free_left=free_left,
                free_center=free_center,
                free_right=free_right,
                free_danger=free_danger,
                caution_active=caution_active,
                reason="Bumper critically blocked / boxed in -> reversing left",
            )

        # 2. Imminent obstacle in bumper strip or dead-end ahead -> Crisp in-place pivot
        if free_danger < self.cfg.danger_stop_threshold or all_blocked:
            turn_pwm = _apply_stiction_floor(int(round(self.cfg.turn_speed * speed_mult)), min_pwm)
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

        # 3. Continuous steering while moving forward with anti-stall torque floor
        steer = self.cfg.kp_steer * (free_right - free_left)
        if free_center < self.cfg.center_caution_threshold:
            urgency = (self.cfg.center_caution_threshold - free_center) / max(
                self.cfg.center_caution_threshold, 1e-6
            )
            direction = 1.0 if turn_right else -1.0
            steer += direction * 0.55 * urgency

        steer = float(np.clip(steer, -1.0, 1.0))

        clearance_scale = float(np.clip(free_center, 0.0, 1.0))
        turn_slowdown = 1.0 - 0.20 * abs(steer)
        throttle = self.cfg.min_throttle + (
            self.cfg.max_throttle - self.cfg.min_throttle
        ) * clearance_scale * turn_slowdown
        throttle = float(np.clip(throttle, self.cfg.min_throttle, self.cfg.max_throttle))

        max_pwm = float(self.cfg.base_speed) * speed_mult

        if steer <= -0.22:
            # Decisive veer left: outer right wheel strong, inner left wheel stopped or gentle
            right_pwm = _apply_stiction_floor(int(round(max_pwm)), min_pwm)
            left_pwm = 0 if abs(steer) >= 0.55 else _apply_stiction_floor(int(round(max_pwm * 0.65)), min_pwm)
            if left_pwm >= right_pwm:
                left_pwm = 0
            action = "VEER_LEFT"
            reason = "More open floor on left -> veering left"
        elif steer >= 0.22:
            # Decisive veer right: outer left wheel strong, inner right wheel stopped or gentle
            left_pwm = _apply_stiction_floor(int(round(max_pwm)), min_pwm)
            right_pwm = 0 if abs(steer) >= 0.55 else _apply_stiction_floor(int(round(max_pwm * 0.65)), min_pwm)
            if right_pwm >= left_pwm:
                right_pwm = 0
            action = "VEER_RIGHT"
            reason = "More open floor on right -> veering right"
        else:
            # Clear path ahead -> steady full-torque forward (matches Manual FWD reliability)
            fwd_pwm = _apply_stiction_floor(int(round(throttle * max_pwm)), min_pwm)
            left_pwm = fwd_pwm
            right_pwm = fwd_pwm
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

    def decide(
        self,
        floor_prob_map: np.ndarray,
        detections: Optional[List[Detection]] = None,
        now: Optional[float] = None,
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

        caution_active = False
        caution_label = ""
        caution_set = {c.strip().lower() for c in self.cfg.caution_classes if c.strip()}
        if detections and caution_set:
            for det in detections:
                if det.label.lower() in caution_set and det.closeness >= 0.45:
                    caution_active = True
                    caution_label = det.label
                    break

        t_now = time.perf_counter() if now is None else float(now)
        raw = self._raw_decide(
            free_left=free_left,
            free_center=free_center,
            free_right=free_right,
            free_danger=free_danger,
            caution_active=caution_active,
            caution_label=caution_label,
        )

        # Maneuver commitment: hold current maneuver until timer expires,
        # EXCEPT allow immediate emergency escalation (FORWARD/VEER -> TURN/REVERSE, or TURN -> REVERSE).
        if self._held_action is not None and t_now < self._hold_until:
            is_emergency_upgrade = (
                (self._held_action in ("FORWARD", "VEER_LEFT", "VEER_RIGHT") and raw.action.startswith(("TURN_", "REVERSE")))
                or (self._held_action.startswith("TURN_") and raw.action.startswith("REVERSE"))
            )
            if not is_emergency_upgrade:
                return AvoidanceDecision(
                    action=self._held_action,
                    left_pwm=self._held_pwm[0],
                    right_pwm=self._held_pwm[1],
                    throttle=self._held_throttle,
                    steer=self._held_steer,
                    free_left=free_left,
                    free_center=free_center,
                    free_right=free_right,
                    free_danger=free_danger,
                    caution_active=caution_active,
                    reason=f"{self._held_reason} (holding)",
                )

        return self._commit(raw, t_now)
