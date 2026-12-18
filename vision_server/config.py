"""Central configuration for the Floor-Segmentation Robot Vision Server."""

from dataclasses import dataclass, field


@dataclass
class VisionConfig:
    # --- Video Input ---
    # Use "0" for laptop webcam testing, or ESP32-CAM MJPEG URL e.g. "http://192.168.4.1:81/stream"
    source: str = "http://192.168.4.1:81/stream"
    input_width: int = 320
    input_height: int = 240

    # --- Primary Segmentation Model (from thebaynal/esp32-floor-obstacle-avoidance) ---
    floor_seg_model_path: str = "weights/floor_seg_b0.onnx"
    device: str = "auto"  # "auto" (prefers CUDA -> CPU), "cuda", or "cpu"
    use_fp16: bool = True

    # --- Optional YOLOv8n Object Overlay (off by default for maximum FPS; toggleable live) ---
    yolo_model_name: str = "yolov8n.pt"
    enable_yolo: bool = False
    yolo_conf: float = 0.40
    yolo_imgsz: int = 320
    yolo_every_n_frames: int = 2

    # --- Floor Segmentation Steering Policy (matches finetune_pretrained.yaml + reverse guard) ---
    roi_top_ratio: float = 0.50            # Evaluate lower 50% of image (floor ahead)
    danger_top_ratio: float = 0.82         # Bottom 18% front-bumper danger strip
    floor_prob_threshold: float = 0.55     # Pixel >= 0.55 -> safe floor, < 0.55 -> obstacle
    danger_stop_threshold: float = 0.35    # Bumper clearance < 35% -> pivot turn toward open side
    reverse_threshold: float = 0.15        # Bumper clearance < 15% (or boxed-in) -> reverse & turn
    center_caution_threshold: float = 0.60 # Center clearance < 60% -> add decisive avoidance push
    kp_steer: float = 1.4
    max_throttle: float = 0.90
    min_throttle: float = 0.50
    ema_alpha: float = 0.45                # Temporal smoothing factor on probability map

    # Optional YOLO caution slowdown when a person/pet is detected close ahead
    person_slowdown_factor: float = 0.65

    # --- Motor PWM Limits (DRV8833 range: -255..255) ---
    base_speed: int = 225    # Maximum forward/differential PWM scaling (higher torque to overcome gearbox stiction)
    turn_speed: int = 200    # Pivot turn PWM
    reverse_speed: int = 180 # Reverse avoidance PWM

    # --- ESP32-CAM UDP Motor Target ---
    esp_ip: str = "192.168.4.1"
    esp_udp_port: int = 4210
    dry_run: bool = False  # True = compute instructions without sending UDP packets

    # --- Hosted Server ---
    host: str = "0.0.0.0"
    port: int = 8000
    show_window: bool = False

    # Classes highlighted as caution objects when YOLO overlay is enabled
    caution_classes: tuple[str, ...] = field(default_factory=lambda: ("person", "cat", "dog"))
