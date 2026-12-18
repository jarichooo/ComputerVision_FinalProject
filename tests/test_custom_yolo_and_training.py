"""Tests for custom transfer-learned YOLO integration, capture tool, and Colab notebook helpers."""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
VISION_DIR = REPO_ROOT / "vision_server"
TRAINING_DIR = REPO_ROOT / "training"

for p in (str(VISION_DIR), str(TRAINING_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import capture_dataset
from avoidance import FloorAvoidanceController
from config import VisionConfig
from models.floor_seg_model import OnnxFloorSegmenter, preprocess_bgr_to_tensor, resolve_onnx_path
from models.yolo_model import Detection, YoloDetector, _validate_model_source
from motor_client import UdpMotorClient
from server import build_config_from_args, create_app, parse_args
from visualizer import render_hud


class TestFloorSegmentationModelAndAvoidance(unittest.TestCase):
    def test_real_floor_seg_onnx_inference_and_preprocessing(self) -> None:
        onnx_path = VISION_DIR / "weights" / "floor_seg_b0.onnx"
        if not onnx_path.is_file():
            self.skipTest(f"ONNX weights not present at {onnx_path}")

        resolved = resolve_onnx_path("weights/floor_seg_b0.onnx")
        self.assertEqual(resolved.resolve(), onnx_path.resolve())

        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        chw = preprocess_bgr_to_tensor(frame, 384, 288)
        self.assertEqual(chw.shape, (3, 288, 384))
        self.assertEqual(chw.dtype, np.float32)

        seg = OnnxFloorSegmenter(onnx_path=onnx_path, device="cpu", ema_alpha=0.45)
        self.assertEqual((seg.input_width, seg.input_height), (384, 288))
        prob, infer_ms = seg.predict(frame, smooth=True)
        self.assertEqual(prob.shape, (240, 320))
        self.assertEqual(prob.dtype, np.float32)
        self.assertGreaterEqual(float(prob.min()), 0.0)
        self.assertLessEqual(float(prob.max()), 1.0)
        self.assertGreater(infer_ms, 0.0)

    def test_floor_avoidance_all_maneuvers(self) -> None:
        cfg = VisionConfig(base_speed=225, turn_speed=215, reverse_speed=200, min_motor_pwm=165)
        ctrl = FloorAvoidanceController(cfg)

        # 1. All clear floor -> FORWARD with strong torque >= min_motor_pwm
        clear = np.full((240, 320), 0.90, dtype=np.float32)
        dec_fwd = ctrl.decide(clear, now=0.0)
        self.assertEqual(dec_fwd.action, "FORWARD")
        self.assertGreaterEqual(dec_fwd.left_pwm, cfg.min_motor_pwm)
        self.assertEqual(dec_fwd.left_pwm, dec_fwd.right_pwm)

        # 2. Obstacle on left half of ROI (after forward hold expires) -> VEER_RIGHT
        left_blocked = np.full((240, 320), 0.90, dtype=np.float32)
        left_blocked[120:200, :110] = 0.05
        dec_vr = ctrl.decide(left_blocked, now=1.0)
        self.assertEqual(dec_vr.action, "VEER_RIGHT")
        self.assertGreater(dec_vr.left_pwm, dec_vr.right_pwm)
        self.assertGreaterEqual(dec_vr.left_pwm, cfg.min_motor_pwm)

        # 3. Emergency bumper obstacle interrupts VEER immediately (no waiting for hold timer!) -> TURN_LEFT
        bumper_blocked = np.full((240, 320), 0.90, dtype=np.float32)
        bumper_blocked[120:, 213:] = 0.05     # right zone blocked, left zone open
        bumper_blocked[197:, 120:240] = 0.05  # bumper strip (x=80..240) has 25% open -> pivot
        dec_tl = ctrl.decide(bumper_blocked, now=1.05)
        self.assertEqual(dec_tl.action, "TURN_LEFT")
        self.assertLessEqual(dec_tl.left_pwm, -cfg.min_motor_pwm)
        self.assertGreaterEqual(dec_tl.right_pwm, cfg.min_motor_pwm)

        # 3b. Noisy clear frame 100ms later MUST hold TURN_LEFT so the robot finishes turning cleanly
        dec_held = ctrl.decide(clear, now=1.15)
        self.assertEqual(dec_held.action, "TURN_LEFT")

        # 4. Completely blocked / boxed in -> emergency REVERSE interrupts TURN immediately
        boxed_in = np.full((240, 320), 0.02, dtype=np.float32)
        dec_rev = ctrl.decide(boxed_in, now=1.20)
        self.assertTrue(dec_rev.action.startswith("REVERSE_"))
        self.assertLessEqual(dec_rev.left_pwm, -cfg.min_motor_pwm)
        self.assertLessEqual(dec_rev.right_pwm, -cfg.min_motor_pwm)

    def test_udp_motor_client_payload_format(self) -> None:
        client = UdpMotorClient("127.0.0.1", 4210, dry_run=False)
        real_sock = client._sock
        fake_sock = MagicMock()
        client._sock = fake_sock
        try:
            client.send(165, -165, action="TURN_RIGHT")
            fake_sock.sendto.assert_called_once_with(b"TURN_RIGHT:165,-165\n", ("127.0.0.1", 4210))
            client.stop()
            self.assertEqual(fake_sock.sendto.call_args[0][0], b"STOP:0,0\n")
        finally:
            client._sock = real_sock
            client.close()


class TestYoloModelValidationAndInference(unittest.TestCase):
    def test_validate_rejects_empty_and_missing_local_paths(self) -> None:
        with self.assertRaises(ValueError):
            _validate_model_source("   ")
        with self.assertRaises(FileNotFoundError):
            _validate_model_source("weights/nonexistent_best.pt")
        with self.assertRaises(FileNotFoundError):
            _validate_model_source(str(REPO_ROOT / "does_not_exist.pt"))
        # Missing bare custom filename (not a stock Ultralytics model) should fail fast
        with self.assertRaises(FileNotFoundError):
            _validate_model_source("best.pt")
        # Stock Ultralytics name without path separator should pass validation
        self.assertEqual(_validate_model_source("yolov8n.pt"), "yolov8n.pt")
        self.assertEqual(_validate_model_source("yolo11s.pt"), "yolo11s.pt")

    def test_validate_resolves_relative_to_vision_server_dir(self) -> None:
        import models.yolo_model as ym

        with tempfile.TemporaryDirectory() as tmp:
            fake_server_dir = Path(tmp)
            fake_weights = fake_server_dir / "weights" / "best.pt"
            fake_weights.parent.mkdir(parents=True)
            fake_weights.write_bytes(b"pt")
            with patch.object(ym, "_VISION_SERVER_DIR", fake_server_dir):
                resolved = _validate_model_source("weights/best.pt")
                self.assertEqual(Path(resolved).resolve(), fake_weights.resolve())

    def test_real_yolo_detector_with_local_weights(self) -> None:
        weights_path = VISION_DIR / "yolov8n.pt"
        if not weights_path.is_file():
            self.skipTest(f"Local weights not present at {weights_path}")

        det = YoloDetector(
            model_name=str(weights_path),
            device="cpu",
            conf=0.01,   # should clamp to 0.05
            use_fp16=False,
            imgsz=32,    # should clamp to 64
        )
        self.assertAlmostEqual(det.conf, 0.05)
        self.assertEqual(det.imgsz, 64)
        self.assertEqual(det.display_name, "yolov8n.pt")
        self.assertIn(0, det.class_names)
        self.assertEqual(det.class_names[0], "person")

        import io
        from contextlib import redirect_stdout, redirect_stderr

        det_320 = YoloDetector(model_name=str(weights_path), device="cpu", conf=0.40, use_fp16=False, imgsz=320)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        closeness = np.full((240, 320), 0.5, dtype=np.float32)
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            results = det_320.detect(frame, closeness_map=closeness)
        self.assertIsInstance(results, list)
        combined_logs = buf_out.getvalue() + buf_err.getvalue()
        self.assertNotIn("'half' is deprecated", combined_logs)


class TestServerCliAndApiIntegration(unittest.TestCase):
    def test_cli_custom_yolo_flags_and_clamping(self) -> None:
        args = parse_args([
            "--source", "0",
            "--dry-run",
            "--enable-yolo",
            "--yolo-weights", "weights/best.pt",
            "--yolo-conf", "0.55",
            "--yolo-imgsz", "640",
            "--caution-classes", " Person , Cone , ",
        ])
        cfg = build_config_from_args(args)
        self.assertTrue(cfg.enable_yolo)
        self.assertEqual(cfg.yolo_model_name, "weights/best.pt")
        self.assertAlmostEqual(cfg.yolo_conf, 0.55)
        self.assertEqual(cfg.yolo_imgsz, 640)
        self.assertEqual(cfg.caution_classes, ("person", "cone"))

        args_empty = parse_args(["--caution-classes", "", "--yolo-conf", "5.0", "--yolo-imgsz", "16"])
        cfg_empty = build_config_from_args(args_empty)
        self.assertFalse(cfg_empty.enable_yolo)
        self.assertEqual(cfg_empty.caution_classes, ())
        self.assertAlmostEqual(cfg_empty.yolo_conf, 0.95)
        self.assertEqual(cfg_empty.yolo_imgsz, 64)

    def test_fastapi_status_ws_predict_and_config_update(self) -> None:
        from fastapi.testclient import TestClient

        fake_seg = MagicMock()
        fake_seg.device_label = "ONNX CPU"
        fake_seg.display_name = "floor_seg_b0.onnx"
        fake_seg.input_width = 384
        fake_seg.input_height = 288
        fake_seg.predict.return_value = (np.full((240, 320), 0.9, dtype=np.float32), 12.5)

        fake_yolo = MagicMock()
        fake_yolo.class_names = {0: "cone", 1: "chair", 2: "person"}
        fake_yolo.conf = 0.40
        fake_yolo.detect.return_value = []

        cfg = VisionConfig(
            source="0",
            dry_run=True,
            enable_yolo=True,
            yolo_model_name="weights/best.pt",
            yolo_conf=0.40,
            yolo_imgsz=640,
            caution_classes=("person", "cone"),
        )

        with patch("server.OnnxFloorSegmenter", return_value=fake_seg), \
             patch("server.YoloDetector", return_value=fake_yolo) as mock_yolo_cls:
            app = create_app(cfg, start_auto=False, enable_stream=False)
            with TestClient(app) as client:
                mock_yolo_cls.assert_called_once_with(
                    model_name="weights/best.pt",
                    device="auto",
                    conf=0.40,
                    use_fp16=True,
                    imgsz=640,
                )

                r_status = client.get("/status")
                self.assertEqual(r_status.status_code, 200)
                body = r_status.json()
                self.assertEqual(body["seg_model"], "floor_seg_b0.onnx")
                self.assertEqual(body["yolo_model"], "best.pt")
                self.assertEqual(body["yolo_classes"], ["cone", "chair", "person"])

                with client.websocket_connect("/ws") as ws:
                    ws_msg = ws.receive_json()
                    self.assertEqual(ws_msg["seg_model"], "floor_seg_b0.onnx")
                    self.assertIn("clearance", ws_msg["decision"])

                r_cfg = client.post("/config", json={"yolo_conf": 0.62, "floor_prob_threshold": 0.60})
                self.assertEqual(r_cfg.status_code, 200)
                self.assertAlmostEqual(r_cfg.json()["config"]["yolo_conf"], 0.62)
                self.assertAlmostEqual(r_cfg.json()["config"]["floor_prob_threshold"], 0.60)
                self.assertAlmostEqual(fake_yolo.conf, 0.62)

                # Test /predict endpoint
                ok, enc = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
                self.assertTrue(ok)
                r_pred = client.post("/predict", files={"file": ("test.jpg", enc.tobytes(), "image/jpeg")})
                self.assertEqual(r_pred.status_code, 200)
                self.assertEqual(r_pred.json()["decision"]["action"], "FORWARD")

                # Test /connect runtime switching to another teammate's robot IP
                r_conn = client.post("/connect", json={"esp_ip": "192.168.1.77"})
                self.assertEqual(r_conn.status_code, 200)
                self.assertEqual(r_conn.json()["source"], "http://192.168.1.77:81/stream")
                self.assertEqual(r_conn.json()["esp_ip"], "192.168.1.77")

                # Test /discover endpoint when a robot replies
                with patch("server.discover_esp32_robot", return_value=("192.168.4.1", 81, 4210)):
                    r_disc = client.post("/discover")
                    self.assertEqual(r_disc.status_code, 200)
                    self.assertTrue(r_disc.json()["ok"])
                    self.assertEqual(r_disc.json()["esp_ip"], "192.168.4.1")

                # Verify /manual NEVER hijacks AUTO mode
                client.post("/mode", json={"mode": "auto"})
                r_man_blocked = client.post("/manual", json={"left_pwm": 0, "right_pwm": 0})
                self.assertEqual(r_man_blocked.status_code, 200)
                self.assertFalse(r_man_blocked.json()["ok"])
                self.assertEqual(client.get("/status").json()["mode"], "auto")

                # Switching explicitly to MANUAL allows /manual commands
                client.post("/mode", json={"mode": "manual"})
                r_man_ok = client.post("/manual", json={"left_pwm": 200, "right_pwm": 200})
                self.assertTrue(r_man_ok.json()["ok"])
                self.assertEqual(client.get("/status").json()["mode"], "manual")

    def test_enabling_yolo_at_runtime_with_missing_weights_returns_400_safely(self) -> None:
        from fastapi.testclient import TestClient

        fake_seg = MagicMock()
        fake_seg.device_label = "ONNX CPU"
        fake_seg.display_name = "floor_seg_b0.onnx"
        fake_seg.input_width = 384
        fake_seg.input_height = 288

        cfg = VisionConfig(
            source="0",
            dry_run=True,
            enable_yolo=False,
            yolo_model_name="weights/does_not_exist_best.pt",
        )

        with patch("server.OnnxFloorSegmenter", return_value=fake_seg):
            app = create_app(cfg, start_auto=False, enable_stream=False)
            with TestClient(app) as client:
                r_err = client.post("/config", json={"enable_yolo": True})
                self.assertEqual(r_err.status_code, 400)
                self.assertIn("not found", r_err.json()["detail"].lower())
                self.assertFalse(client.get("/status").json()["config"]["enable_yolo"])

    def test_dashboard_exposes_perception_controls_and_ws(self) -> None:
        html = (VISION_DIR / "dashboard.html").read_text(encoding="utf-8")
        for token in ('id="b-seg"', 'id="b-ws"', 'id="b-yolo"', 'id="s-fth"', 'id="s-dth"', 'id="s-rth"', 'id="s-yconf"', 'id="cmd-act"', "/ws"):
            self.assertIn(token, html)


class TestAvoidanceAndVisualizerCustomClasses(unittest.TestCase):
    def test_case_insensitive_caution_classes_and_empty_caution(self) -> None:
        floor_clear = np.full((240, 320), 0.90, dtype=np.float32)
        det = Detection(label="Person", confidence=0.88, bbox=(100, 60, 180, 200), closeness=0.55)

        cfg = VisionConfig(caution_classes=("person",))
        ctrl = FloorAvoidanceController(cfg)
        dec = ctrl.decide(floor_clear, [det])
        self.assertTrue(dec.caution_active)

        cfg_none = VisionConfig(caution_classes=())
        ctrl_none = FloorAvoidanceController(cfg_none)
        dec_none = ctrl_none.decide(floor_clear, [det])
        self.assertFalse(dec_none.caution_active)
        self.assertGreater(dec_none.left_pwm, dec.left_pwm)

    def test_render_hud_handles_floor_mask_and_optional_yolo(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        prob_map = np.full((240, 320), 0.85, dtype=np.float32)
        cfg = VisionConfig(enable_yolo=True, caution_classes=("CONE",))
        ctrl = FloorAvoidanceController(cfg)
        det = Detection(label="cone", confidence=0.91, bbox=(50, 50, 120, 160), closeness=0.50)
        dec = ctrl.decide(prob_map, [det])

        hud = render_hud(frame, prob_map, [det], dec, cfg, fps=20.0, latency_ms=15.0, device_label="ONNX CPU", mode="auto")
        self.assertEqual(hud.shape, (240 + 48, 640, 3))

        cfg.enable_yolo = False
        hud_off = render_hud(frame, prob_map, [], dec, cfg, fps=25.0, latency_ms=12.0, device_label="ONNX CPU", mode="stop")
        self.assertEqual(hud_off.shape, (240 + 48, 640, 3))


class TestCaptureDatasetUtility(unittest.TestCase):
    def test_helpers_and_frame_saving(self) -> None:
        self.assertEqual(capture_dataset.parse_source("0"), 0)
        self.assertEqual(capture_dataset.parse_source("http://192.168.4.1:81/stream"), "http://192.168.4.1:81/stream")
        with self.assertRaises(ValueError):
            capture_dataset.parse_source("   ")

        self.assertEqual(capture_dataset.sanitize_prefix("chair/leg 1!"), "chair_leg_1_")
        self.assertEqual(capture_dataset.sanitize_prefix("   "), "frame")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "caps"
            frame = np.full((240, 320, 3), 128, dtype=np.uint8)
            p1 = capture_dataset.save_capture_frame(frame, out_dir, "box", 1, quality=90, resize=(160, 120))
            p2 = capture_dataset.save_capture_frame(frame, out_dir, "box", 1, quality=90)
            self.assertTrue(p1.is_file())
            self.assertTrue(p2.is_file())
            self.assertNotEqual(p1, p2)

            img1 = cv2.imread(str(p1))
            self.assertEqual(img1.shape[:2], (120, 160))

            with self.assertRaises(ValueError):
                capture_dataset.save_capture_frame(np.array([], dtype=np.uint8), out_dir, "box", 2)

    def test_cli_argument_validation(self) -> None:
        self.assertEqual(capture_dataset.main(["--interval", "-1"]), 2)
        self.assertEqual(capture_dataset.main(["--count", "-5"]), 2)
        self.assertEqual(capture_dataset.main(["--headless", "--interval", "0"]), 2)
        self.assertEqual(capture_dataset.main(["--width", "320", "--height", "0"]), 2)
        self.assertEqual(capture_dataset.main(["--width", "-320", "--height", "0"]), 2)
        self.assertEqual(capture_dataset.main(["--source", "   "]), 2)

    def test_capture_reconnects_after_stream_drop_and_saves(self) -> None:
        frame = np.full((120, 160, 3), 90, dtype=np.uint8)

        class _FlakyCap:
            def __init__(self, fail_after_first: bool) -> None:
                self.calls = 0
                self.fail_after_first = fail_after_first
                self.released = False

            def isOpened(self) -> bool:
                return True

            def read(self):
                self.calls += 1
                if self.fail_after_first and self.calls > 1:
                    return False, None
                return True, frame

            def release(self) -> None:
                self.released = True

        caps = [_FlakyCap(fail_after_first=True), _FlakyCap(fail_after_first=False)]
        idx = {"i": 0}

        def _fake_open(*_a, **_kw):
            c = caps[min(idx["i"], len(caps) - 1)]
            idx["i"] += 1
            return c

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(capture_dataset, "open_capture", side_effect=_fake_open), \
                 patch.object(capture_dataset.time, "sleep", return_value=None):
                rc = capture_dataset.main([
                    "--source", "http://192.168.4.1:81/stream",
                    "--out", tmp,
                    "--interval", "0.001",
                    "--count", "2",
                    "--headless",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(idx["i"], 2)  # proved reconnect occurred
            self.assertEqual(len(list(Path(tmp).glob("*.jpg"))), 2)


class TestColabNotebookValidityAndHelpers(unittest.TestCase):
    def test_notebook_json_and_all_code_cells_parse(self) -> None:
        nb_path = TRAINING_DIR / "YOLOv8n_Transfer_Learning_Colab.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 10)

        code_sources = []
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                lines = [ln for ln in cell["source"] if not ln.lstrip().startswith("!")]
                src = "".join(lines)
                ast.parse(src, filename=f"notebook_cell_{idx}")
                code_sources.append(src)

        self.assertGreaterEqual(len(code_sources), 8)

    def test_notebook_yaml_normalizer_and_label_resolver_on_roboflow_layout(self) -> None:
        nb_path = TRAINING_DIR / "YOLOv8n_Transfer_Learning_Colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))

        # Extract helper definitions from notebook AST
        helper_names = {
            "_find_data_yaml",
            "_normalize_data_yaml",
            "_resolve_label_path",
            "_load_yaml_for_audit",
            "_collect_split_images",
            "_parse_yolo_label_bbox",
        }
        ns = {"Path": Path, "yaml": yaml, "IMG_EXTS": {".jpg", ".jpeg", ".png", ".bmp", ".webp"}}
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(ln for ln in cell["source"] if not ln.lstrip().startswith("!"))
            tree = ast.parse(src)
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name in helper_names:
                    mod = ast.Module(body=[node], type_ignores=[])
                    exec(compile(mod, "<notebook>", "exec"), ns)

        for name in helper_names:
            self.assertIn(name, ns)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Confirm __MACOSX metadata is ignored when finding data.yaml
            (tmp_path / "__MACOSX").mkdir()
            (tmp_path / "__MACOSX" / "data.yaml").write_bytes(b"\x00\x05\xffinvalid")

            root = tmp_path / "roboflow_export"
            (root / "train" / "images").mkdir(parents=True)
            (root / "train" / "labels").mkdir(parents=True)
            (root / "valid" / "images").mkdir(parents=True)
            (root / "valid" / "labels").mkdir(parents=True)

            img_path = root / "train" / "images" / "frame_001.jpg"
            img_path.write_bytes(b"fake")
            lbl_path = ns["_resolve_label_path"](img_path)
            self.assertEqual(lbl_path, root / "train" / "labels" / "frame_001.txt")

            raw_yaml = root / "data.yaml"
            raw_yaml.write_text(
                yaml.safe_dump({
                    "train": ["../train/images"],  # list entry must not crash
                    "val": "../valid/images",
                    "test": "../test/images",
                    "nc": 2,
                    "names": ["chair", "person"],
                }),
                encoding="utf-8",
            )

            found_yaml = ns["_find_data_yaml"](tmp_path)
            self.assertEqual(found_yaml.resolve(), raw_yaml.resolve())

            fixed = ns["_normalize_data_yaml"](found_yaml)
            self.assertTrue(fixed.is_file())
            resolved = yaml.safe_load(fixed.read_text(encoding="utf-8"))
            self.assertEqual(Path(resolved["train"]).resolve(), (root / "train" / "images").resolve())
            self.assertEqual(Path(resolved["val"]).resolve(), (root / "valid" / "images").resolve())
            self.assertNotIn("test", resolved)  # non-existent test dir stripped cleanly

            # Confirm _load_yaml_for_audit honors `path:` and _collect_split_images reads .txt lists
            txt_list = root / "train_list.txt"
            txt_list.write_text("train/images/frame_001.jpg\n", encoding="utf-8")
            ext_yaml_dir = tmp_path / "other_dir"
            ext_yaml_dir.mkdir()
            ext_yaml = ext_yaml_dir / "custom.yaml"
            ext_yaml.write_text(
                yaml.safe_dump({"path": str(root), "train": "train_list.txt", "val": "valid/images", "names": ["chair"]}),
                encoding="utf-8",
            )
            loaded_cfg, loaded_root = ns["_load_yaml_for_audit"](ext_yaml)
            self.assertEqual(loaded_root, root.resolve())
            collected = ns["_collect_split_images"](loaded_cfg["train"], loaded_root)
            self.assertEqual(collected, [img_path.resolve()])

            # Confirm _parse_yolo_label_bbox handles both bbox (5 tokens) and polygon (>=7 tokens)
            bbox_parsed = ns["_parse_yolo_label_bbox"](["0", "0.5", "0.5", "0.2", "0.4"], 100, 100)
            self.assertEqual(bbox_parsed, (0, 40, 30, 60, 70))
            poly_parsed = ns["_parse_yolo_label_bbox"](["1", "0.1", "0.2", "0.5", "0.2", "0.5", "0.8", "0.1", "0.8"], 100, 100)
            self.assertEqual(poly_parsed, (1, 10, 20, 50, 80))


if __name__ == "__main__":
    unittest.main()
