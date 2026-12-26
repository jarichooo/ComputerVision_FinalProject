# vision-drive — Obstacle Avoidance AI Model

**vision-drive** is an autonomous obstacle-avoidance robot powered by an **AI-Thinker ESP32-CAM** + **DRV8833** (4 motors wired in 2 pairs) and a laptop-hosted **SegFormer-B0 Floor Segmentation Server** using `floor_seg_b0.onnx` from [`thebaynal/esp32-floor-obstacle-avoidance`](https://github.com/thebaynal/esp32-floor-obstacle-avoidance).

> **100% Offline Operation (No Router or Internet Required):** The ESP32-CAM creates its own Wi-Fi hotspot (`ESP32-CAM-Monitor`, IP `192.168.4.1`). Any teammate simply connects their laptop straight to the robot's hotspot and runs `python server.py`.

- **Thin ESP32-CAM Node (`ESP32_CAM_Monitor/ESP32_CAM_Monitor.ino`):** Boots directly into Wi-Fi Hotspot mode (`192.168.4.1`, Wi-Fi sleep disabled), streams low-latency QVGA (`320×240`) MJPEG on port `81`, listens on **UDP port `4210`** for steering/motor instructions, and drives your soldered **DRV8833** (`IN1=GPIO12`, `IN2=GPIO13`, `IN3=GPIO14`, `IN4=GPIO15`) with a **400 ms safety watchdog** and 45 ms direction-reversal deadtime.
- **Heavy Perception Backend (`vision_server/`):** Runs **`floor_seg_b0.onnx`** (SegFormer-B0 indoor floor segmentation, `384×288`) locally via ONNX Runtime (auto CUDA GPU → CPU), computes open-floor clearance (`Left / Center / Right / Front Bumper`), and sends real-time instructions (`FORWARD`, `VEER_LEFT`, `VEER_RIGHT`, `TURN_LEFT`, `TURN_RIGHT`, `REVERSE_LEFT`, `REVERSE_RIGHT`, `STOP`) to `192.168.4.1:4210`.
- **Live HTML Perception Viewer (`http://localhost:8000`):** Self-contained offline web dashboard showing how the robot perceives its camera feed (**Green = Safe Floor / Red = Obstacle**, SegFormer probability mask, steering arrow, 4-zone clearance meters, live **WebSocket `/ws`** telemetry, tuning sliders, and `WASD` / `Space` manual override).

---

## Soldered DRV8833 Pinout (AI-Thinker ESP32-CAM)

> Do **not** insert an SD card — the SD slot shares GPIO 12–15. Power the DRV8833 + 4 motors from a separate battery pack with **common GND** tied to the ESP32-CAM.

| DRV8833 Pin | ESP32-CAM Pin | Motor Pair |
| :---: | :---: | :--- |
| `IN1` | **GPIO 12** | Left motors (Channel A) |
| `IN2` | **GPIO 13** | Left motors (Channel A) |
| `IN3` | **GPIO 14** | Right motors (Channel B) |
| `IN4` | **GPIO 15** | Right motors (Channel B) |

*(If a wheel pair spins backwards or left/right are swapped, flip `INVERT_LEFT_MOTOR`, `INVERT_RIGHT_MOTOR`, or `SWAP_LEFT_RIGHT` in `ESP32_CAM_Monitor.ino`.)*

---

## Setup & Run (Works Offline on Any Teammate's Laptop)

> See [SETUP_MANUAL.md](SETUP_MANUAL.md) for the full wiring, flashing, calibration, and troubleshooting guide.

### 1. Clone & Install *(only needs internet once)*
```powershell
git clone https://github.com/jarichooo/ComputerVision_FinalProject.git
cd ComputerVision_FinalProject\vision_server
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(On an NVIDIA GPU laptop for CUDA acceleration: `pip uninstall -y onnxruntime; pip install onnxruntime-gpu`)*

> `vision_server/weights/floor_seg_b0.onnx` (15.2 MB) is already included in this repo, so no internet is needed when running the robot.

### 2. Connect Laptop Directly to the ESP32-CAM Hotspot
Power on the robot and connect your laptop's Wi-Fi to:
- **SSID:** `ESP32-CAM-Monitor`
- **Password:** `12345678`
- **Robot IP:** `192.168.4.1` *(always fixed — no router or `secrets.h` needed)*

### 3. Start the Backend Server
```powershell
python server.py
```
Open **http://localhost:8000** to view the robot's live perception (**Green = Safe Floor / Red = Obstacle**) and click **AUTO** *(or press **Space** for instant E-Stop / **W/A/S/D** for manual drive)*.

### Quick Webcam Dry-Run (No ESP32 Required)
```powershell
python server.py --source 0 --dry-run
```

*(Optional: add `--enable-yolo --yolo-weights weights/best.pt` to also draw Colab-trained YOLOv8n bounding boxes on the perception viewer.)*

---

## Backend Endpoints

| Endpoint | Protocol | Purpose |
| :--- | :---: | :--- |
| `/` | `GET` | Live HTML Robot Perception Viewer (100% offline) |
| `/video_feed` | `GET` | Annotated MJPEG perception stream (Floor overlay + Probability mask) |
| `/ws` | `WS` | Real-time WebSocket backend telemetry (~10 Hz) |
| `/status` | `GET` | JSON status snapshot |
| `/predict` | `POST` | Upload an image (`file`) → floor clearance & steering JSON |
| `/mode` | `POST` | Switch drive mode (`stop` / `auto` / `manual`) |
| `/manual` | `POST` | Manual drive (`{"left_pwm": 160, "right_pwm": 160}`) |
| `/connect` | `POST` | Switch robot IP or camera source at runtime |
| `/config` | `POST` | Live-tune floor/danger/reverse thresholds, max PWM, optional YOLO |
| `/reset` | `POST` | Reset temporal EMA smoothing |
