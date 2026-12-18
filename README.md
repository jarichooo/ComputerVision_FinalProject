# Computer Vision Final Project — Floor-Segmentation Obstacle Avoidance Robot

Autonomous obstacle-avoidance robot powered by an **AI-Thinker ESP32-CAM** + **DRV8833** (4 motors wired in 2 pairs) and a laptop-hosted **SegFormer-B0 Floor Segmentation Server** using `floor_seg_b0.onnx` from [`thebaynal/esp32-floor-obstacle-avoidance`](https://github.com/thebaynal/esp32-floor-obstacle-avoidance).

- **Thin ESP32-CAM Node (`ESP32_CAM_Monitor/ESP32_CAM_Monitor.ino`):** Streams low-latency QVGA (`320×240`) MJPEG with Wi-Fi modem sleep disabled, listens on **UDP port `4210`** for steering/motor instructions, and drives your soldered **DRV8833** (`IN1=GPIO12`, `IN2=GPIO13`, `IN3=GPIO14`, `IN4=GPIO15`) with a **400 ms safety watchdog** and direction-reversal deadtime.
- **Heavy Perception Backend (`vision_server/`):** Runs **`floor_seg_b0.onnx`** (SegFormer-B0 indoor floor segmentation, `384×288`) via ONNX Runtime (auto CUDA GPU → CPU), computes open-floor clearance (`Left / Center / Right / Front Bumper`), and sends real-time instructions (`FORWARD`, `VEER_LEFT`, `VEER_RIGHT`, `TURN_LEFT`, `TURN_RIGHT`, `REVERSE_LEFT`, `REVERSE_RIGHT`, `STOP`) to the ESP32-CAM.
- **Live HTML Perception Viewer (`http://localhost:8000`):** Shows exactly how the robot perceives its camera feed (**Green = Safe Floor / Red = Obstacle**, SegFormer probability mask, steering arrow, 4-zone clearance meters, live **WebSocket `/ws`** telemetry, tuning sliders, and `WASD` / `Space` manual override).

---

## Soldered DRV8833 Pinout (AI-Thinker ESP32-CAM)

> Do **not** insert an SD card — the SD slot shares GPIO 12–15. Power the DRV8833 + 4 motors from a separate battery pack with **common GND** tied to the ESP32-CAM.

| DRV8833 Pin | ESP32-CAM Pin | Motor Pair |
| :---: | :---: | :--- |
| `IN1` | **GPIO 12** | Left motors (Channel A) |
| `IN2` | **GPIO 13** | Left motors (Channel A) |
| `IN3` | **GPIO 14** | Right motors (Channel B) |
| `IN4` | **GPIO 15** | Right motors (Channel B) |

*(If a wheel pair spins backwards or left/right are swapped, flip `INVERT_LEFT_MOTOR`, `INVERT_RIGHT_MOTOR`, or `SWAP_LEFT_RIGHT` at the top of `ESP32_CAM_Monitor.ino`.)*

---

## Setup & Run (Works on Any Teammate's Laptop)

### 1. Clone & Install
```powershell
git clone https://github.com/jarichooo/ComputerVision_FinalProject.git
cd ComputerVision_FinalProject\vision_server
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(On an NVIDIA GPU laptop for CUDA acceleration: `pip uninstall -y onnxruntime; pip install onnxruntime-gpu`)*

> `vision_server/weights/floor_seg_b0.onnx` (15.2 MB, from `thebaynal/esp32-floor-obstacle-avoidance`) is already included in this repo so it works immediately — even offline on the ESP32-CAM hotspot.

### 2. Connect to the Robot (Zero Hardcoded Laptop IPs!)
You can connect from **any** laptop in either mode:
- **Option A — Robot Hotspot (Easiest for demos):** Join Wi-Fi **`ESP32-CAM-Monitor`** (password `12345678`).
- **Option B — Shared Wi-Fi / Phone Hotspot:** Put your Wi-Fi credentials in `ESP32_CAM_Monitor/secrets.h` (copied from `secrets.h.example`) and connect your laptop to the same Wi-Fi. The ESP32 advertises mDNS (`esp32-robot.local`) and responds to automatic UDP discovery.

### 3. Start the Backend Server
```powershell
python server.py
```
The server **auto-discovers** the ESP32-CAM on Hotspot or shared Wi-Fi and prints both your **Local** (`http://localhost:8000`) and **LAN** (`http://<your-ip>:8000`) URLs.
Open **http://localhost:8000** to view the robot's live perception (**Green = Safe Floor / Red = Obstacle**), switch robot IP or click **Find** anytime, and press **AUTO** *(or **Space** for instant E-Stop / **W/A/S/D** for manual drive)*.

### Quick Webcam Dry-Run (No ESP32 Required)
```powershell
python server.py --source 0 --dry-run
```

*(Optional: add `--enable-yolo --yolo-weights weights/best.pt` to also draw Colab-trained YOLOv8n bounding boxes on the perception viewer.)*

---

## Backend Endpoints

| Endpoint | Protocol | Purpose |
| :--- | :---: | :--- |
| `/` | `GET` | Live HTML Robot Perception Viewer |
| `/video_feed` | `GET` | Annotated MJPEG perception stream (Floor overlay + Probability mask) |
| `/ws` | `WS` | Real-time WebSocket backend telemetry (~10 Hz) |
| `/status` | `GET` | JSON status snapshot |
| `/predict` | `POST` | Upload an image (`file`) → floor clearance & steering JSON |
| `/mode` | `POST` | Switch drive mode (`stop` / `auto` / `manual`) |
| `/manual` | `POST` | Manual drive (`{"left_pwm": 160, "right_pwm": 160}`) |
| `/config` | `POST` | Live-tune floor/danger/reverse thresholds, max PWM, optional YOLO |
| `/reset` | `POST` | Reset temporal EMA smoothing |
