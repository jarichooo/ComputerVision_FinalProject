# Robot Setup & Operations Manual

Complete step-by-step guide to wire, flash, run, calibrate, and troubleshoot the **ESP32-CAM + DRV8833 Floor-Segmentation Obstacle Avoidance Robot**.

---

## 1. How the System Works

```text
┌─────────────────────────────────────────────┐
│        ROBOT (AI-Thinker ESP32-CAM)         │
│  • Streams QVGA (320×240) MJPEG (Port 81)   │
│  • Receives UDP motor commands (Port 4210)  │
│  • Drives DRV8833 on GPIO 12, 13, 14, 15    │
│  • 400 ms auto-stop safety watchdog         │
└───────────────┬────────────────▲────────────┘
                │ MJPEG Video    │ UDP: ACTION:L,R
                ▼                │
┌─────────────────────────────────────────────┐
│     LAPTOP BACKEND SERVER (vision_server)   │
│  • Runs SegFormer-B0 (floor_seg_b0.onnx)    │
│  • Segments Safe Floor vs. Obstacles        │
│  • Decides FORWARD / VEER / TURN / REVERSE  │
│  • Serves Live HTML Perception Viewer :8000 │
└───────────────────────┬─────────────────────┘
                        │ Browser (HTTP + WebSocket /ws)
                        ▼
              http://localhost:8000
```

- The **ESP32-CAM** stays lightweight — it only streams video and executes motor PWM instructions.
- The **laptop server** handles all AI inference (`floor_seg_b0.onnx`) and renders the live HTML perception viewer.
- **No laptop IP is hardcoded on the ESP32-CAM**, so any teammate can pull this repo and connect to the robot from their own laptop.

---

## 2. Hardware Wiring & Power (Read Carefully!)

### 2.1 DRV8833 ↔ AI-Thinker ESP32-CAM Pinout

> **IMPORTANT:** Do **NOT** insert a microSD card into the ESP32-CAM. The SD card slot shares GPIO 12, 13, 14, and 15.

| DRV8833 Pin | ESP32-CAM Pin | Function |
| :---: | :---: | :--- |
| `IN1` | **GPIO 12** | Left motor pair — Channel A1 |
| `IN2` | **GPIO 13** | Left motor pair — Channel A2 |
| `IN3` | **GPIO 14** | Right motor pair — Channel B1 |
| `IN4` | **GPIO 15** | Right motor pair — Channel B2 |
| `GND` | **GND** | **Common ground (REQUIRED!)** |
| `EEP` / `STBY` *(if present)* | `3.3V` / `VCC` | Must be HIGH to enable outputs (some DRV8833 boards have a solder jumper on the back labeled `J2` / `EEP`) |

### 2.2 Wiring the 4 Motors to the DRV8833
Wire the 4 DC gear motors in **two parallel pairs** (skid-steer / differential drive):
- **Left Front + Left Rear motors** (in parallel) → DRV8833 **`OUT1` & `OUT2`**
- **Right Front + Right Rear motors** (in parallel) → DRV8833 **`OUT3` & `OUT4`**

### 2.3 Power Supply (Prevents Brownout Resets!)
**Never power the motors and the ESP32-CAM from the same weak 5V regulator.** Motor stall currents cause voltage drops that reboot the ESP32-CAM mid-drive.
- **Motors (`DRV8833 VCC` & `GND`):** Dedicated battery pack (e.g., **2S LiPo 7.4V** or **4×AA 6V**; DRV8833 accepts 2.7V–10.8V).
- **ESP32-CAM (`5V` & `GND`):** Separate clean 5V source (USB power bank or dedicated 5V buck converter).
- **Common Ground:** Connect a wire between **ESP32-CAM `GND`** and **DRV8833 `GND`** so the PWM signals share a reference.

### 2.4 Camera Mounting Tip
- Mount the ESP32-CAM **upright** (ribbon cable at bottom or match `vflip`/`hmirror`), slightly elevated (~10–20 cm above the floor), and tilted **~10–15° downward** so the floor ahead fills the **lower 50%** of the frame.

---

## 3. Flashing the ESP32-CAM Firmware

### 3.1 Arduino IDE Setup
1. Install **Arduino IDE 2.x**.
2. Go to **File → Preferences → Additional Boards Manager URLs** and add:
   ```text
   https://espressif.github.io/arduino-esp32/package_esp32_index.json
   ```
3. Go to **Tools → Board → Boards Manager**, search **`esp32`**, and install **`esp32` by Espressif Systems**.
4. Open `ESP32_CAM_Monitor/ESP32_CAM_Monitor.ino`.
5. Configure **Tools**:
   - **Board:** `AI Thinker ESP32-CAM`
   - **Partition Scheme:** `Huge APP (3MB No OTA/1MB SPIFFS)`
   - **Upload Speed:** `115200` (or `460800` if using an ESP32-CAM-MB board)
   - **Port:** Select the COM port of your ESP32-CAM-MB / FTDI adapter.

### 3.2 Wi-Fi Mode Selection (Before Uploading)
Choose one of two connection modes:
- **Mode A — Robot Hotspot (Easiest for demos & any teammate):**
  - Leave `secrets.h` absent, **or** set `#define FORCE_AP_MODE true` on line 35 of `ESP32_CAM_Monitor.ino`.
  - The robot creates its own Wi-Fi network:
    - **SSID:** `ESP32-CAM-Monitor`
    - **Password:** `12345678`
    - **Robot IP:** `192.168.4.1`
- **Mode B — Shared Router / Phone Hotspot (Keeps internet on laptop):**
  - Copy `ESP32_CAM_Monitor/secrets.h.example` → `ESP32_CAM_Monitor/secrets.h` (gitignored).
  - Put your Wi-Fi SSID & password inside `secrets.h`.
  - If that Wi-Fi isn't available later (e.g., at school), the ESP32 automatically falls back to Hotspot Mode after 10 seconds!

### 3.3 Upload & Verify
1. If using a bare FTDI adapter (not an ESP32-CAM-MB dock), jumper **`IO0` to `GND`**, press **RST**, click **Upload**, then remove the `IO0` jumper and press **RST**.
2. Open **Serial Monitor** at **`115200` baud**. You should see:
   ```text
   === ESP32-CAM Robot Node Ready ===
   Mode   : AP Hotspot | IP: 192.168.4.1 (mDNS: esp32-robot.local)
   Stream : http://192.168.4.1:81/stream (QVGA)
   Status : http://192.168.4.1/status
   UDP    : 192.168.4.1:4210 (IN1=12 IN2=13 IN3=14 IN4=15)
   Camera : OK (err=0x0)
   ```

---

## 4. Setting Up the Backend Server (Any Teammate's Laptop)

### 4.1 Prerequisites
- **Git** and **Python 3.10–3.13** installed.
- Make sure your GitHub account has access to `jarichooo/ComputerVision_FinalProject`.

### 4.2 Clone & Install Dependencies
Open **PowerShell** (or Terminal):

```powershell
git clone https://github.com/jarichooo/ComputerVision_FinalProject.git
cd ComputerVision_FinalProject\vision_server

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**On a laptop with an NVIDIA GPU (CUDA — recommended for 40–60+ FPS):**
```powershell
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
```

> **Note:** The trained SegFormer-B0 model (`vision_server/weights/floor_seg_b0.onnx`, 15.2 MB) is already included in the repository — no extra download needed!

---

## 5. Step-by-Step Bring-Up & Testing

Follow these 4 phases in order the first time you set up the robot.

### Phase 1 — Test the AI Server with Your Laptop Webcam (No Robot Needed)
```powershell
cd ComputerVision_FinalProject
.\vision_server\.venv\Scripts\python.exe vision_server\server.py --source 0 --dry-run
```
1. Open **http://localhost:8000** in your browser.
2. Verify you see:
   - **Left video:** Camera overlaid with **Green (Safe Floor)** and **Red (Obstacle)** + steering arrow.
   - **Right video:** SegFormer-B0 floor probability mask + `L / C / R` clearance bars.
   - Top badge shows **`WS: Live`** and **`Device: ONNX CUDA`** (or **`ONNX CPU`**).
3. Press **`Ctrl+C`** in the terminal when done.

---

### Phase 2 — Connect Laptop to the Robot & Bench-Test Motors
> **Safety:** Put the robot on a box/stand so all 4 wheels spin freely off the ground!

1. Power on the ESP32-CAM and DRV8833 battery pack.
2. Connect your laptop Wi-Fi to **`ESP32-CAM-Monitor`** (password: `12345678`) — *or join the same Wi-Fi/phone hotspot as the robot*.
3. Start the backend server (zero flags needed — it auto-discovers the robot!):
   ```powershell
   cd ComputerVision_FinalProject
   .\vision_server\.venv\Scripts\python.exe vision_server\server.py
   ```
   *(If Windows Defender Firewall pops up, click **Allow access** on Private networks so UDP port 4210 and port 8000 work.)*
4. Open **http://localhost:8000**.
   - If the camera badge still says `Waiting`, click **`Find`** in the **Robot Connection** panel (or type the ESP32 IP printed in Serial Monitor, e.g., `192.168.4.1`, and click **`Connect`**).
5. Hold the on-screen **`FWD (W)`**, **`LEFT (A)`**, **`RIGHT (D)`**, and **`REV (S)`** buttons (or use your keyboard `W/A/S/D` + `Space` to stop) to verify all 4 wheels spin in the right direction.

---

### Phase 3 — Fix Motor Direction (If Any Side Spins Wrong)
If any wheels spin the wrong way during Phase 2, open `ESP32_CAM_Monitor/ESP32_CAM_Monitor.ino` (lines 83–85), change the matching flag to `true`, and re-upload:

| Symptom during `FWD` / `LEFT` / `RIGHT` | Fix in `ESP32_CAM_Monitor.ino` |
| :--- | :--- |
| **Left** wheels spin backwards on `FWD` | `#define INVERT_LEFT_MOTOR true` |
| **Right** wheels spin backwards on `FWD` | `#define INVERT_RIGHT_MOTOR true` |
| Both sides spin backwards on `FWD` | Set **both** `INVERT_LEFT_MOTOR` and `INVERT_RIGHT_MOTOR` to `true` |
| Pressing `LEFT` turns right (and `RIGHT` turns left) | `#define SWAP_LEFT_RIGHT true` |

---

### Phase 4 — Live Autonomous Obstacle Avoidance
1. Place the robot on the floor with open space ahead.
2. Check **http://localhost:8000**:
   - Confirm the open floor in front of the robot turns **Green** and walls/obstacles turn **Red**.
   - Confirm **Left / Center / Right / Bumper Clearance** bars are high (> 60%) when clear and drop (< 35%) when you put your hand or a box in front of the camera.
3. Keep one hand near the **`Spacebar`** (instant E-Stop!).
4. Click **`AUTO`**!
   - The server will continuously send **`FORWARD`**, **`VEER_LEFT`**, **`VEER_RIGHT`**, **`TURN_LEFT`**, **`TURN_RIGHT`**, **`REVERSE_LEFT`**, and **`REVERSE_RIGHT`** over UDP to the ESP32-CAM.
   - Press **`Spacebar`** or click **`STOP`** anytime to halt immediately.

---

## 6. Understanding & Tuning the HTML Perception Viewer

| Control / Visual | What It Means / When to Adjust |
| :--- | :--- |
| **Green Overlay** | Pixels classified as **safe drivable floor** (`prob >= Floor Prob Threshold`). |
| **Red Overlay** | Pixels classified as **obstacles** (walls, chair legs, boxes, people, shadows). |
| **Yellow Lines** | The **lower 50% ROI** split into **Left / Center / Right** clearance zones. |
| **Orange Box (Bottom Center)** | The **Front Bumper Danger Strip** (bottom 18%). Triggers immediate pivot or reverse. |
| **Floor Prob Threshold** *(default `0.55`)* | Raise (`0.60–0.70`) to be more conservative/cautious; lower (`0.40–0.50`) if shiny/dark floors flicker red. |
| **Bumper Turn Threshold** *(default `0.35`)* | If bumper open-floor drops below this %, robot pivots (`TURN_LEFT` / `TURN_RIGHT`). |
| **Reverse Threshold** *(default `0.15`)* | If bumper open-floor drops below this % (or boxed in), robot backs up (`REVERSE_LEFT` / `REVERSE_RIGHT`). |
| **Max Motor PWM** *(default `185`)* | Lower (`120–150`) if the robot moves too fast for tight indoor spaces; raise (`200–240`) for carpet/heavy chassis. |
| **Optional YOLOv8n Overlay** | Off by default for maximum FPS. Check the box (or launch with `--enable-yolo --yolo-weights weights/best.pt`) to draw bounding boxes + slow down near `person`/`cat`/`dog`. |

---

## 7. Quick Command Reference

```powershell
# Standard live run (auto-discovers ESP32-CAM on Hotspot or shared Wi-Fi)
python vision_server\server.py

# Explicit IP run (if auto-discovery is blocked by campus/router isolation)
python vision_server\server.py --source http://192.168.4.1:81/stream --esp-ip 192.168.4.1

# Webcam dry-run test (no ESP32 required)
python vision_server\server.py --source 0 --dry-run

# Live run + optional custom Colab-trained YOLOv8n bounding boxes
python vision_server\server.py --enable-yolo --yolo-weights weights/best.pt --yolo-conf 0.40

# Run automated verification suite (17 unit & ONNX tests)
.\vision_server\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 8. Troubleshooting Cheat Sheet

| Problem | Likely Cause | Fix |
| :--- | :--- | :--- |
| **ESP32-CAM won't boot when DRV8833 is wired** | **GPIO 12** is pulled HIGH at boot (boot-strapping pin). | Confirm DRV8833 is powered properly (its inputs pull LOW internally) and no external pull-up resistor is on GPIO 12. Test unplugging GPIO 12 during boot to confirm. |
| **ESP32-CAM resets / disconnects Wi-Fi as soon as motors spin** | **Brownout** from sharing power rail with motors. | Power DRV8833 + motors from a separate battery pack and give ESP32-CAM its own 5V supply, keeping **GND connected together**. Add a 470 µF–1000 µF capacitor across DRV8833 `VCC`/`GND` if needed. |
| **`Camera: FAIL` in Serial Monitor** | Loose camera ribbon cable or insufficient 5V current (< 500 mA). | Reseat the OV2640 ribbon cable firmly, verify you selected **`AI Thinker ESP32-CAM`** in Arduino IDE, and use a strong 5V 2A supply. |
| **Motors hum/buzz but don't turn** | PWM too low for DC gear motor static friction, or battery weak, or `EEP` pin floating. | Raise **Max Motor PWM** slider to `190–230`, check battery voltage, and ensure DRV8833 `EEP`/`STBY` pin is HIGH. |
| **Server says `Waiting` / `Find` finds nothing** | Laptop is on wrong Wi-Fi, or Windows Firewall is blocking UDP/port 4210. | Connect laptop to `ESP32-CAM-Monitor` hotspot, verify `http://192.168.4.1/status` opens in your browser, and allow Python through Windows Firewall. |
| **Video stream is upside-down or mirrored** | Camera module orientation on chassis. | Open `http://<esp-ip>/control?var=vflip&val=1` (or `hmirror&val=1`) in your browser to flip it immediately. |
| **Low FPS (< 5 FPS) on CPU laptop** | Running on CPU with YOLOv8n enabled. | Keep **Optional YOLOv8n Overlay** unchecked, or run on a teammate's NVIDIA laptop with `onnxruntime-gpu` installed. |
| **Robot jitters or stops every 0.5s** | Wi-Fi packet loss triggering the 400 ms watchdog. | Use **ESP32-CAM Hotspot Mode** (`ESP32-CAM-Monitor`) instead of congested school Wi-Fi so the laptop talks directly to the ESP32 with zero router hops. |
