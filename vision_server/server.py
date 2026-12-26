"""Hosted Robot Vision Server (SegFormer-B0 Floor Segmentation ONNX + Optional YOLOv8n).

Runs a FastAPI web server + real-time CV inference loop that:
  1. Pulls low-latency QVGA MJPEG frames from the ESP32-CAM (or webcam --source 0)
  2. Runs floor_seg_b0.onnx (from thebaynal/esp32-floor-obstacle-avoidance) to segment
     safe drivable floor vs. obstacles
  3. Optionally overlays YOLOv8n bounding boxes (stock or custom Colab best.pt)
  4. Computes steering/avoidance instructions (FORWARD, VEER_LEFT/RIGHT, TURN_LEFT/RIGHT,
     REVERSE_LEFT/RIGHT, STOP) and streams DRV8833 PWM commands over UDP port 4210
  5. Hosts an HTML perception viewer (GET /), annotated MJPEG stream (GET /video_feed),
     live WebSocket telemetry (WS /ws), status JSON (GET /status), and REST inference (POST /predict).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

# Ensure local modules resolve whether run from repo root or vision_server/
SERVER_DIR = Path(__file__).resolve().parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from avoidance import AvoidanceDecision, FloorAvoidanceController
from config import VisionConfig
from models import Detection, OnnxFloorSegmenter, YoloDetector
from motor_client import (
    UdpMotorClient,
    discover_esp32_robot,
    extract_host_from_source,
    get_local_lan_ip,
)
from stream_reader import LatestFrameReader
from visualizer import render_hud


class ModeRequest(BaseModel):
    mode: str  # "stop", "auto", "manual"


class ManualDriveRequest(BaseModel):
    left_pwm: int
    right_pwm: int


class ConnectRobotRequest(BaseModel):
    esp_ip: Optional[str] = None
    source: Optional[str] = None
    esp_port: Optional[int] = None


class ConfigUpdateRequest(BaseModel):
    floor_prob_threshold: Optional[float] = None
    danger_stop_threshold: Optional[float] = None
    reverse_threshold: Optional[float] = None
    center_caution_threshold: Optional[float] = None
    base_speed: Optional[int] = None
    turn_hold_sec: Optional[float] = None
    enable_yolo: Optional[bool] = None
    yolo_every_n_frames: Optional[int] = None
    yolo_conf: Optional[float] = None


class RobotVisionRuntime:
    """Owns the SegFormer-B0 ONNX model, optional YOLOv8n, real-time loop, and telemetry."""

    def __init__(self, cfg: VisionConfig, start_auto: bool = False, enable_stream: bool = True) -> None:
        self.cfg = cfg
        self.enable_stream = enable_stream

        # Start safely in STOP mode if real motors are enabled (unless --auto is passed)
        self.mode: str = "auto" if (start_auto or cfg.dry_run) else "stop"
        self._manual_pwm: tuple[int, int] = (0, 0)
        self._manual_action: str = "MANUAL"
        self._manual_ts: float = 0.0

        print(f"[VisionServer] Loading SegFormer-B0 ONNX ({cfg.floor_seg_model_path})...")
        self.seg_model = OnnxFloorSegmenter(
            onnx_path=cfg.floor_seg_model_path,
            device=cfg.device,
            ema_alpha=cfg.ema_alpha,
        )
        self.device_label = self.seg_model.device_label
        print(
            f"[VisionServer] Floor segmentation ready on {self.device_label} "
            f"({self.seg_model.input_width}x{self.seg_model.input_height})"
        )

        self.yolo_model: Optional[YoloDetector] = None
        if cfg.enable_yolo:
            print(f"[VisionServer] Loading optional YOLOv8 ({cfg.yolo_model_name})...")
            self.yolo_model = YoloDetector(
                model_name=cfg.yolo_model_name,
                device=cfg.device,
                conf=cfg.yolo_conf,
                use_fp16=cfg.use_fp16,
                imgsz=cfg.yolo_imgsz,
            )
            print(f"[VisionServer] YOLOv8 ready ({len(self.yolo_model.class_names)} classes)")

        self.controller = FloorAvoidanceController(cfg)
        self.motor = UdpMotorClient(cfg.esp_ip, cfg.esp_udp_port, dry_run=cfg.dry_run)
        self.reader: Optional[LatestFrameReader] = (
            LatestFrameReader(cfg.source, cfg.input_width, cfg.input_height) if enable_stream else None
        )

        self._lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._motor_thread: Optional[threading.Thread] = None
        self._auto_cmd: tuple[int, int, str] = (0, 0, "STOP")
        self._last_vision_ts: float = 0.0

        self._latest_hud_jpeg: Optional[bytes] = None
        self._latest_detections: List[Detection] = []
        self._latest_decision = AvoidanceDecision(
            action="STOP",
            left_pwm=0,
            right_pwm=0,
            throttle=0.0,
            steer=0.0,
            free_left=0.0,
            free_center=0.0,
            free_right=0.0,
            free_danger=0.0,
            caution_active=False,
            reason="Waiting for ESP32-CAM video stream",
        )
        self._fps: float = 0.0
        self._latency_ms: float = 0.0
        self._infer_ms: float = 0.0
        self._frame_count: int = 0

    def start(self) -> None:
        if not self.enable_stream or self._running:
            return
        self._running = True
        assert self.reader is not None
        self.reader.start()
        self._thread = threading.Thread(target=self._loop, name="vision-pipeline", daemon=True)
        self._thread.start()
        self._motor_thread = threading.Thread(target=self._motor_loop, name="motor-udp-sender", daemon=True)
        self._motor_thread.start()

    def stop(self) -> None:
        self._running = False
        if self._motor_thread is not None:
            self._motor_thread.join(timeout=2.0)
            self._motor_thread = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self.reader is not None:
            self.reader.stop()
        self.motor.close()
        if self.cfg.show_window:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    def _motor_loop(self) -> None:
        """Steady-rate UDP sender (~10 Hz).

        Decouples motor command cadence from vision FPS:
          - On slow CPU laptops (2-3 FPS): keeps feeding the ESP32 every 100 ms so the
            400 ms safety watchdog never stutters mid-maneuver.
          - On fast GPU laptops (40-60 FPS): caps UDP output at 10 Hz so the ESP32 is
            never flooded with rapid command changes.
        """
        period = 1.0 / max(2.0, float(self.cfg.udp_send_hz))
        while self._running:
            now = time.perf_counter()
            connected = self.reader.connected if self.reader else False
            with self._lock:
                mode = self.mode
                manual_pwm = self._manual_pwm
                manual_action = self._manual_action
                manual_age = now - self._manual_ts
                auto_l, auto_r, auto_act = self._auto_cmd
                vision_age = now - self._last_vision_ts

            if mode == "stop":
                self.motor.stop()
            elif mode == "manual":
                if manual_age < 0.6 and (manual_pwm[0] != 0 or manual_pwm[1] != 0):
                    self.motor.send(manual_pwm[0], manual_pwm[1], action=manual_action)
                else:
                    self.motor.stop()
            else:
                # AUTO mode: send latest command whenever vision produced one recently (< 5.0s)
                if self._last_vision_ts > 0.0 and vision_age < 5.0:
                    self.motor.send(auto_l, auto_r, action=auto_act)
                else:
                    self.motor.stop()

            time.sleep(period)

    def _ensure_yolo_loaded(self) -> Optional[YoloDetector]:
        if not self.cfg.enable_yolo:
            return None
        if self.yolo_model is None:
            self.yolo_model = YoloDetector(
                model_name=self.cfg.yolo_model_name,
                device=self.cfg.device,
                conf=self.cfg.yolo_conf,
                use_fp16=self.cfg.use_fp16,
                imgsz=self.cfg.yolo_imgsz,
            )
        return self.yolo_model

    def set_yolo_enabled(self, enabled: bool) -> bool:
        target = bool(enabled)
        with self._model_lock:
            if target and self.yolo_model is None:
                self.yolo_model = YoloDetector(
                    model_name=self.cfg.yolo_model_name,
                    device=self.cfg.device,
                    conf=self.cfg.yolo_conf,
                    use_fp16=self.cfg.use_fp16,
                    imgsz=self.cfg.yolo_imgsz,
                )
            self.cfg.enable_yolo = target
        return target

    def set_yolo_conf(self, conf: float) -> float:
        clamped = float(np.clip(conf, 0.05, 0.95))
        with self._model_lock:
            self.cfg.yolo_conf = clamped
            if self.yolo_model is not None:
                self.yolo_model.conf = clamped
        return clamped

    def infer_single_frame(
        self,
        frame_bgr: np.ndarray,
        run_yolo: bool = False,
        smooth: bool = False,
    ) -> tuple[np.ndarray, List[Detection], AvoidanceDecision, float]:
        with self._model_lock:
            prob_map, infer_ms = self.seg_model.predict(
                frame_bgr, smooth=smooth, ema_alpha=self.cfg.ema_alpha
            )
            detections: List[Detection] = []
            if run_yolo and self.cfg.enable_yolo:
                detector = self._ensure_yolo_loaded()
                if detector is not None:
                    # Pass (1 - prob_map) as obstacle closeness inside each bounding box
                    detections = detector.detect(frame_bgr, closeness_map=(1.0 - prob_map))
            decision = self.controller.decide(prob_map, detections)
        return prob_map, detections, decision, infer_ms

    def _loop(self) -> None:
        assert self.reader is not None
        last_frame_id = -1
        cached_detections: List[Detection] = []
        ema_fps = 0.0
        prev_t = time.perf_counter()

        while self._running:
            frame, fid, _ = self.reader.read_latest(last_frame_id)
            if frame is None:
                if not self.reader.connected:
                    self.motor.stop()
                time.sleep(0.01)
                continue

            last_frame_id = fid
            t0 = time.perf_counter()

            self._frame_count += 1
            every_n = max(1, int(self.cfg.yolo_every_n_frames))
            should_run_yolo = self.cfg.enable_yolo and (self._frame_count % every_n == 0 or not cached_detections)

            with self._model_lock:
                prob_map, infer_ms = self.seg_model.predict(
                    frame, smooth=True, ema_alpha=self.cfg.ema_alpha
                )
                if should_run_yolo:
                    try:
                        detector = self._ensure_yolo_loaded()
                        cached_detections = (
                            detector.detect(frame, closeness_map=(1.0 - prob_map)) if detector else []
                        )
                    except Exception as exc:
                        print(f"[VisionServer] Disabling optional YOLO after error: {exc}")
                        self.cfg.enable_yolo = False
                        cached_detections = []
                elif not self.cfg.enable_yolo:
                    cached_detections = []

                decision = self.controller.decide(prob_map, cached_detections)

            with self._lock:
                self._auto_cmd = (decision.left_pwm, decision.right_pwm, decision.action)
                self._last_vision_ts = time.perf_counter()
                mode = self.mode
                manual_pwm = self._manual_pwm
                manual_action = self._manual_action
                manual_age = time.perf_counter() - self._manual_ts

            if mode == "stop":
                out_decision = AvoidanceDecision(
                    action="STOP",
                    left_pwm=0,
                    right_pwm=0,
                    throttle=0.0,
                    steer=0.0,
                    free_left=decision.free_left,
                    free_center=decision.free_center,
                    free_right=decision.free_right,
                    free_danger=decision.free_danger,
                    caution_active=decision.caution_active,
                    reason="Stopped (E-Stop / Idle)",
                )
            elif mode == "manual":
                l_pwm, r_pwm = manual_pwm if manual_age < 0.6 else (0, 0)
                active = l_pwm != 0 or r_pwm != 0
                out_decision = AvoidanceDecision(
                    action=manual_action if active else "STOP",
                    left_pwm=l_pwm,
                    right_pwm=r_pwm,
                    throttle=0.0,
                    steer=0.0,
                    free_left=decision.free_left,
                    free_center=decision.free_center,
                    free_right=decision.free_right,
                    free_danger=decision.free_danger,
                    caution_active=decision.caution_active,
                    reason="Manual keyboard/web override" if active else "Manual idle",
                )
            else:
                out_decision = decision
                self.motor.send(out_decision.left_pwm, out_decision.right_pwm, action=out_decision.action)

            t1 = time.perf_counter()
            latency_ms = (t1 - t0) * 1000.0
            dt = max(t1 - prev_t, 1e-3)
            prev_t = t1
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else (0.2 * inst_fps + 0.8 * ema_fps)

            hud = render_hud(
                frame_bgr=frame,
                floor_prob_map=prob_map,
                detections=cached_detections,
                decision=out_decision,
                cfg=self.cfg,
                fps=ema_fps,
                latency_ms=infer_ms,
                device_label=self.device_label,
                mode=mode,
            )

            ok_enc, buf = cv2.imencode(".jpg", hud, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

            with self._lock:
                self._latest_detections = list(cached_detections)
                self._latest_decision = out_decision
                self._fps = ema_fps
                self._latency_ms = latency_ms
                self._infer_ms = infer_ms
                if ok_enc:
                    self._latest_hud_jpeg = buf.tobytes()

            if self.cfg.show_window:
                cv2.imshow("Robot Perception HUD (Press Q to close)", hud)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    self.cfg.show_window = False
                    cv2.destroyAllWindows()

    def set_mode(self, mode: str) -> str:
        m = mode.strip().lower()
        if m not in ("stop", "auto", "manual"):
            raise ValueError("Mode must be 'stop', 'auto', or 'manual'")
        with self._lock:
            self.mode = m
            if m != "manual":
                self._manual_pwm = (0, 0)
        self.controller.reset()
        print(f"[VisionServer] Drive mode -> {m.upper()}")
        if m == "stop":
            self.motor.stop()
        elif m == "auto":
            with self._lock:
                auto_l, auto_r, auto_act = self._auto_cmd
                has_vision = self._last_vision_ts > 0.0
            if has_vision:
                self.motor.send(auto_l, auto_r, action=auto_act)
        return m

    def set_manual_pwm(self, left_pwm: int, right_pwm: int) -> bool:
        """Apply manual PWM ONLY while explicitly in 'manual' mode (never hijacks 'auto')."""
        l = max(-255, min(255, int(left_pwm)))
        r = max(-255, min(255, int(right_pwm)))
        if l == 0 and r == 0:
            action = "STOP"
        elif l > 0 and r > 0:
            action = "FORWARD"
        elif l < 0 and r < 0:
            action = "REVERSE"
        elif l < r:
            action = "TURN_LEFT"
        else:
            action = "TURN_RIGHT"
        with self._lock:
            if self.mode != "manual":
                return False
            self._manual_pwm = (l, r)
            self._manual_action = action
            self._manual_ts = time.perf_counter()
        self.motor.send(l, r, action=action)
        return True

    def reset_smoothing(self) -> None:
        with self._model_lock:
            self.seg_model.reset_smoothing()
            self.controller.reset()

    def reconnect_robot(
        self,
        esp_ip: Optional[str] = None,
        source: Optional[str] = None,
        esp_port: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Switch camera stream source and/or ESP32-CAM UDP motor target at runtime."""
        new_source = (source or "").strip()
        new_ip = (esp_ip or "").strip()
        new_port = int(esp_port) if esp_port is not None else self.cfg.esp_udp_port

        if new_ip and not new_source:
            new_source = f"http://{new_ip}:81/stream"
        elif new_source and not new_ip:
            extracted = extract_host_from_source(new_source)
            if extracted:
                new_ip = extracted

        if new_ip:
            self.cfg.esp_ip = new_ip
            self.cfg.esp_udp_port = new_port
            self.motor.set_target(new_ip, new_port)

        if new_source:
            self.cfg.source = new_source
            if self.reader is not None:
                self.reader.stop()
                self.reader = LatestFrameReader(new_source, self.cfg.input_width, self.cfg.input_height)
                if self._running:
                    self.reader.start()

        self.reset_smoothing()
        return {
            "source": self.cfg.source,
            "esp_ip": self.cfg.esp_ip,
            "esp_udp_port": self.cfg.esp_udp_port,
        }

    def auto_discover_and_connect(self) -> Optional[Dict[str, Any]]:
        found = discover_esp32_robot(udp_port=self.cfg.esp_udp_port, timeout_s=1.2)
        if not found:
            return None
        ip, stream_port, udp_port = found
        return self.reconnect_robot(
            esp_ip=ip,
            source=f"http://{ip}:{stream_port}/stream",
            esp_port=udp_port,
        )

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_hud_jpeg

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            yolo_classes = list(self.yolo_model.class_names.values()) if self.yolo_model is not None else []
            return {
                "connected": self.reader.connected if self.reader else False,
                "source": self.cfg.source if self.enable_stream else "REST-only",
                "mode": self.mode,
                "device": self.device_label,
                "seg_model": self.seg_model.display_name,
                "yolo_model": Path(self.cfg.yolo_model_name).name,
                "yolo_classes": yolo_classes,
                "dry_run": self.cfg.dry_run,
                "esp_target": f"{self.cfg.esp_ip}:{self.cfg.esp_udp_port}",
                "udp_sent_count": self.motor.packets_sent,
                "last_udp_payload": self.motor.last_payload,
                "last_udp_error": self.motor.last_error,
                "fps": round(self._fps, 1),
                "latency_ms": round(self._latency_ms, 1),
                "infer_ms": round(self._infer_ms, 1),
                "decision": self._latest_decision.to_dict(),
                "detections": [d.to_dict() for d in self._latest_detections],
                "config": {
                    "floor_prob_threshold": self.cfg.floor_prob_threshold,
                    "danger_stop_threshold": self.cfg.danger_stop_threshold,
                    "reverse_threshold": self.cfg.reverse_threshold,
                    "center_caution_threshold": self.cfg.center_caution_threshold,
                    "base_speed": self.cfg.base_speed,
                    "turn_hold_sec": self.cfg.turn_hold_sec,
                    "enable_yolo": self.cfg.enable_yolo,
                    "yolo_every_n_frames": self.cfg.yolo_every_n_frames,
                    "yolo_conf": self.cfg.yolo_conf,
                    "yolo_imgsz": self.cfg.yolo_imgsz,
                    "caution_classes": list(self.cfg.caution_classes),
                },
            }


def create_app(cfg: VisionConfig, start_auto: bool = False, enable_stream: bool = True) -> FastAPI:
    runtime: Optional[RobotVisionRuntime] = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal runtime
        runtime = RobotVisionRuntime(cfg, start_auto=start_auto, enable_stream=enable_stream)
        runtime.start()
        try:
            yield
        finally:
            runtime.stop()

    app = FastAPI(
        title="vision-drive — Robot Perception Server (SegFormer-B0 Floor Segmentation)",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    dashboard_path = SERVER_DIR / "dashboard.html"

    @app.get("/", response_class=HTMLResponse)
    def index():
        if not dashboard_path.exists():
            return HTMLResponse("<h2>dashboard.html not found</h2>", status_code=404)
        return HTMLResponse(
            dashboard_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/status")
    def status():
        assert runtime is not None
        return runtime.get_status()

    @app.websocket("/ws")
    async def telemetry_websocket(websocket: WebSocket):
        """Real-time WebSocket stream of robot perception & motor instructions (~10 Hz)."""
        assert runtime is not None
        await websocket.accept()
        try:
            while True:
                await websocket.send_json(runtime.get_status())
                await asyncio.sleep(0.10)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    @app.get("/video_feed")
    def video_feed():
        assert runtime is not None

        def generator():
            while True:
                jpg = runtime.get_latest_jpeg()
                if jpg is None:
                    time.sleep(0.05)
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
                time.sleep(0.033)

        return StreamingResponse(generator(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/mode")
    def set_mode(req: ModeRequest):
        assert runtime is not None
        try:
            new_mode = runtime.set_mode(req.mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "mode": new_mode}

    @app.post("/manual")
    def set_manual(req: ManualDriveRequest):
        assert runtime is not None
        applied = runtime.set_manual_pwm(req.left_pwm, req.right_pwm)
        return {"ok": applied, "mode": runtime.mode, "left_pwm": req.left_pwm, "right_pwm": req.right_pwm}

    @app.post("/reset")
    def reset_filter():
        assert runtime is not None
        runtime.reset_smoothing()
        return {"ok": True}

    @app.post("/connect")
    def connect_robot(req: ConnectRobotRequest):
        assert runtime is not None
        if not req.esp_ip and not req.source:
            raise HTTPException(status_code=400, detail="Provide esp_ip or source")
        info = runtime.reconnect_robot(esp_ip=req.esp_ip, source=req.source, esp_port=req.esp_port)
        return {"ok": True, **info}

    @app.post("/discover")
    def discover_robot():
        assert runtime is not None
        info = runtime.auto_discover_and_connect()
        if info is None:
            return {
                "ok": False,
                "detail": "No ESP32-CAM responded to UDP discovery. Ensure your laptop is on the ESP32-CAM-Monitor hotspot or same Wi-Fi.",
            }
        return {"ok": True, **info}

    @app.post("/config")
    def update_config(req: ConfigUpdateRequest):
        assert runtime is not None
        if req.floor_prob_threshold is not None:
            runtime.cfg.floor_prob_threshold = float(np.clip(req.floor_prob_threshold, 0.20, 0.90))
        if req.danger_stop_threshold is not None:
            runtime.cfg.danger_stop_threshold = float(np.clip(req.danger_stop_threshold, 0.10, 0.80))
        if req.reverse_threshold is not None:
            runtime.cfg.reverse_threshold = float(np.clip(req.reverse_threshold, 0.02, 0.60))
        if req.center_caution_threshold is not None:
            runtime.cfg.center_caution_threshold = float(np.clip(req.center_caution_threshold, 0.20, 0.90))
        if req.base_speed is not None:
            runtime.cfg.base_speed = int(np.clip(req.base_speed, 70, 255))
        if req.turn_hold_sec is not None:
            hold = float(np.clip(req.turn_hold_sec, 0.10, 1.50))
            runtime.cfg.turn_hold_sec = hold
            runtime.cfg.reverse_hold_sec = round(min(1.60, hold + 0.10), 2)
        if req.enable_yolo is not None:
            try:
                runtime.set_yolo_enabled(req.enable_yolo)
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        if req.yolo_every_n_frames is not None:
            runtime.cfg.yolo_every_n_frames = max(1, int(req.yolo_every_n_frames))
        if req.yolo_conf is not None:
            runtime.set_yolo_conf(req.yolo_conf)
        return {"ok": True, "config": runtime.get_status()["config"]}

    @app.post("/predict")
    async def predict_image(file: UploadFile = File(...)):
        """Standalone REST inference endpoint: upload a JPEG/PNG -> floor clearance & steering JSON."""
        assert runtime is not None
        data = await file.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        t0 = time.perf_counter()
        _, detections, decision, infer_ms = runtime.infer_single_frame(
            frame, run_yolo=runtime.cfg.enable_yolo, smooth=False
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "latency_ms": round(elapsed_ms, 1),
            "infer_ms": round(infer_ms, 1),
            "device": runtime.device_label,
            "seg_model": runtime.seg_model.display_name,
            "yolo_model": Path(runtime.cfg.yolo_model_name).name if runtime.cfg.enable_yolo else None,
            "decision": decision.to_dict(),
            "detections": [d.to_dict() for d in detections],
        }

    return app


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hosted Robot Perception Server (SegFormer-B0 ONNX)")
    p.add_argument(
        "--source",
        default="http://192.168.4.1:81/stream",
        help="ESP32-CAM Hotspot MJPEG URL (default: http://192.168.4.1:81/stream), 'auto', or webcam index (e.g. 0)",
    )
    p.add_argument(
        "--model",
        default="weights/floor_seg_b0.onnx",
        help="Path to SegFormer-B0 floor segmentation .onnx model",
    )
    p.add_argument(
        "--esp-ip",
        default="192.168.4.1",
        help="ESP32-CAM IP for UDP motor commands (default: 192.168.4.1 on ESP32-CAM-Monitor hotspot)",
    )
    p.add_argument("--esp-port", type=int, default=4210, help="ESP32-CAM UDP port")
    p.add_argument("--dry-run", action="store_true", help="Compute instructions without sending UDP packets")
    p.add_argument("--auto", action="store_true", help="Start directly in autonomous driving mode")
    p.add_argument("--no-stream", action="store_true", help="Disable live video loop (host REST /predict API only)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Inference device")
    p.add_argument("--enable-yolo", action="store_true", help="Enable optional YOLOv8n bounding-box overlay at startup")
    p.add_argument(
        "--yolo-weights",
        default="yolov8n.pt",
        help="Path to custom Colab-trained YOLO .pt weights (e.g. weights/best.pt) or stock model name",
    )
    p.add_argument("--yolo-conf", type=float, default=0.40, help="YOLO detection confidence threshold (0.05-0.95)")
    p.add_argument("--yolo-imgsz", type=int, default=320, help="YOLO inference image size (e.g. 320 or 640)")
    p.add_argument(
        "--caution-classes",
        default=None,
        help="Comma-separated YOLO class names that trigger caution slowdown (default: person,cat,dog)",
    )
    p.add_argument("--yolo-every", type=int, default=2, help="Run optional YOLO every N frames")
    p.add_argument("--host", default="0.0.0.0", help="Server bind address")
    p.add_argument("--port", type=int, default=8000, help="Server HTTP port")
    p.add_argument("--show-window", action="store_true", help="Also display a local OpenCV HUD window")
    return p.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> VisionConfig:
    source = (args.source or "auto").strip()
    esp_ip = (args.esp_ip or "auto").strip()
    esp_port = int(args.esp_port)

    # Resolve "auto" cleanly: reuse explicit URL host if given, otherwise default to Hotspot 192.168.4.1
    if esp_ip.lower() == "auto":
        extracted = extract_host_from_source(source)
        esp_ip = extracted if extracted else "192.168.4.1"
    if source.lower() == "auto":
        source = f"http://{esp_ip}:81/stream"

    kwargs: Dict[str, Any] = {
        "source": source,
        "floor_seg_model_path": args.model,
        "esp_ip": esp_ip,
        "esp_udp_port": esp_port,
        "dry_run": args.dry_run,
        "device": args.device,
        "enable_yolo": bool(args.enable_yolo),
        "yolo_model_name": args.yolo_weights,
        "yolo_conf": float(np.clip(args.yolo_conf, 0.05, 0.95)),
        "yolo_imgsz": max(64, int(args.yolo_imgsz)),
        "yolo_every_n_frames": max(1, args.yolo_every),
        "host": args.host,
        "port": args.port,
        "show_window": args.show_window,
    }
    if args.caution_classes is not None:
        parsed = tuple(c.strip().lower() for c in args.caution_classes.split(",") if c.strip())
        kwargs["caution_classes"] = parsed
    return VisionConfig(**kwargs)


def main() -> None:
    args = parse_args()
    # Optional UDP discovery if user explicitly passes --source auto or --esp-ip auto
    if (args.source or "").strip().lower() == "auto" or (args.esp_ip or "").strip().lower() == "auto":
        if not args.no_stream and not (args.source or "").strip().isdigit():
            print("[VisionServer] Searching for ESP32-CAM robot...")
            found = discover_esp32_robot(udp_port=args.esp_port, timeout_s=1.2)
            if found:
                ip, stream_port, motor_port = found
                print(f"[VisionServer] Found ESP32-CAM robot at {ip} (stream:{stream_port}, udp:{motor_port})")
                if (args.source or "").strip().lower() == "auto":
                    args.source = f"http://{ip}:{stream_port}/stream"
                if (args.esp_ip or "").strip().lower() == "auto":
                    args.esp_ip = ip
                    args.esp_port = motor_port

    cfg = build_config_from_args(args)
    app = create_app(cfg, start_auto=args.auto, enable_stream=not args.no_stream)
    lan_ip = get_local_lan_ip()
    print(f"[VisionServer] ESP32-CAM Target                : {cfg.source} | UDP {cfg.esp_ip}:{cfg.esp_udp_port}")
    print(f"[VisionServer] Robot Perception Viewer (Local) : http://localhost:{cfg.port}")
    print(f"[VisionServer] Robot Perception Viewer (AP/LAN): http://{lan_ip}:{cfg.port}")
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning")


if __name__ == "__main__":
    main()
