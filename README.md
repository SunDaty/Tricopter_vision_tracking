# PBL6 Tricopter Vision — Real-Time Human Detection & Tracking

Real-time onboard human detection, multi-object tracking, and visual servoing for an **ArduPilot / Pixhawk 6C Tricopter UAV**. A single unified Python codebase runs seamlessly across **Gazebo + ArduPilot SITL simulation** and **real flight hardware (Raspberry Pi 5 + Camera Module v3 IMX708)** using layered YAML configuration profiles.

---

## Key Features

- **Edge Detection & Ego-Motion Tracking:** Direct `ncnn.Net` inference with **YOLOv8n (NCNN, FP16)** paired with **ByteTrack** (`supervision`). Bboxes are projected into world-frame azimuth bearings using synchronized `ATTITUDE` yaw telemetry to prevent ID fragmentation during rapid yaw rotations, backed by a multi-cue **Re-Acquisition (`RE-ACQ`)** module (world bearing, bbox scale, HSV torso histogram, and single-person fallback).
- **Dual Outer-Loop Control (`PD + Feedforward` & `Linear MPC`):**
  - **PD + Velocity Feedforward (`controller: pd`):** Latency-compensated bearing error (`theta_target - psi_now`), dt-aware target angular velocity feedforward (`yaw_ff`), hysteresis deadband, slew-rate limiting, and smooth longitudinal velocity control (`Median-3 + EMA` height filtering, Yaw-Priority scaling, and asymmetric acceleration/braking).
  - **Linear MPC (`controller: mpc`):** Pure-NumPy ADMM box-constrained QP solver (`src/mpc.py`) implementing `YawMPC` (second-order delayed yaw model + Luenberger observer + target-rate feedforward) and `DistanceMPC` (asymmetric accel/decel constraints + Yaw-Priority), with bumpless automatic fallback (`PD-FB`) if telemetry drops or the solver does not converge.
- **Raspberry Pi 5 Anti-Brownout & Low-Latency Capture:** Hardware 180° flip via `libcamera.Transform`, full-sensor 2×2 binned IMX708 capture (`2304×1296` → `640×360` 16:9, `66°` HFOV, `queue: false`), bounded CPU threading (`cv2.setNumThreads(1)`, `ncnn_threads: 2`, `imgsz: 416`), minimal HUD, and lazy MJPEG encoding only when web clients are connected.
- **MAVLink Telemetry, Sync & Safety:** Supports `guided_vel` (`SET_POSITION_TARGET_LOCAL_NED`), `guided_nogps` (`SET_ATTITUDE_TARGET`), and `rc_override`. Background reader maintains 50 Hz `ATTITUDE` (with automatic rate-reassert watchdog), `TIMESYNC` clock offset synchronization, `HEARTBEAT` flight-mode/arming state, controller reset upon entering `GUIDED`, `GUIDED`-only debug logging, and hover-stop on shutdown (`q` or `Ctrl+C`).
- **Offline System ID & Flight Analysis:** Includes a yaw dynamics identification tool (`tools/identify_yaw_model.py`) to fit MPC plant parameters directly from real flight logs and a publication-grade flight plotting utility (`tools/plot_flight_report.py`).

---

## Tracking State Machine

```text
  [Click target / auto_lock]
IDLE ─────────────────────────► TRACK ──(target lost)──► COAST (decaying prediction ≤ coast_timeout)
 ▲                                ▲  ▲                         │
 │                                │  └──(ID found / RE-ACQ)────┤
 │                                │                            ▼ (elapsed > coast_timeout)
 └──(reset / elapsed > lost_timeout)──(RE-ACQ)─────────── SEARCH_HOLD (smooth brake to hover)
```

---

## Project Structure

```text
pbl6_tricopter_vision/
├── main.py                      # Unified CLI entrypoint (--real | --sim | --debug | legacy flags)
├── config/
│   ├── common.yaml              # Shared base parameters (detector, tracker, MPC, MAVLink, loop, metrics)
│   ├── raspberry_pi.yaml        # Real-flight RPi 5 + IMX708 + Pixhawk 6C profile (PD default)
│   ├── simulation.yaml          # Gazebo + ArduPilot SITL profile (MPC default, OpenCV GUI)
│   └── mock.yaml                # Hardware-free testing profile (dry-run MAVLink + Web UI)
├── models/
│   ├── yolov8n_ncnn_model/      # YOLOv8n NCNN weights (model.ncnn.param, model.ncnn.bin)
│   └── yolov8n.pt               # PyTorch reference weights
├── src/
│   ├── real_app.py              # Hardware launcher (loads raspberry_pi profile)
│   ├── sim_app.py               # Simulation launcher (loads simulation profile)
│   ├── main_tracker.py          # Main perception-control-telemetry loop & CLI argument handling
│   ├── config_loader.py         # Recursive YAML profile loader (common -> profile -> CLI overrides)
│   ├── camera.py                # PiCameraV3 (Picamera2), GazeboCamera (gz.transport13), MockCamera
│   ├── detector.py              # Direct NCNN YOLOv8n inference + ego-motion-compensated ByteTrack
│   ├── ego_motion.py            # Thread-safe YawHistory interpolation & BearingProjector
│   ├── tracker.py               # TargetTracker state machine, RE-ACQ, PD+FF, and MPC integration
│   ├── controller.py            # PIDController, HysteresisDeadband, SlewRateLimiter, ControlCommand
│   ├── mpc.py                   # Pure-NumPy ADMM BoxQPSolver, YawMPC, and DistanceMPC
│   ├── mavlink_client.py        # MAVLink command interface + ATTITUDE/TIMESYNC/HEARTBEAT reader
│   ├── metrics.py               # Real-time latency, step response, ID quality & GUIDED-only CSV logger
│   ├── visualizer.py            # Full and minimal zero-overhead HUD renderer
│   └── web_server.py            # Flask MJPEG dashboard with click-to-lock and reset endpoints
├── tools/
│   ├── identify_yaw_model.py    # Fit 2nd-order yaw model (K, wn, zeta, delay_s) from flight CSV logs
│   ├── plot_flight_report.py    # Generate flight telemetry plots & pooled summaries from logs/
│   └── read_fc_yaw_params.py    # Read ArduPilot yaw PID/rate parameters over MAVLink
├── tests/                       # Hardware-free unit & closed-loop regression test suites
├── logs/                        # Flight logs (frames.csv, steps.csv, report.txt)
└── requirements.txt
```

---

## Installation

### 1. Clone & Install Python Dependencies

```bash
git clone https://github.com/SunDaty/PBL6_Tricopter_vision.git
cd PBL6_Tricopter_vision
pip install -r requirements.txt
```

### 2. Platform-Specific Setup

- **Raspberry Pi 5 (Real Flight):**
  Install `picamera2` from the system repository (if using a virtual environment, create it with `--system-site-packages`):
  ```bash
  sudo apt update && sudo apt install -y python3-picamera2
  python3 -m venv --system-site-packages drone_env
  source drone_env/bin/activate
  pip install -r requirements.txt
  ```
- **Laptop / Workstation (Gazebo Simulation):**
  Requires Gazebo Harmonic (`gz.transport13` Python bindings) and ArduPilot SITL streaming telemetry on UDP port `14550`.

> Hardware libraries (`picamera2`, `gz.transport13`, `Flask`) are lazily imported so the same codebase runs on both platforms without installing unused drivers.

---

## Usage

### Launch Modes

```bash
# 1. Gazebo + ArduPilot SITL simulation (OpenCV window, MPC enabled by default)
python3 main.py --sim
python3 main.py --sim --debug

# 2. Real flight on Raspberry Pi 5 + Pixhawk 6C (headless + Flask Web UI on :5000, PD+FF default)
python3 main.py --real
python3 main.py --real --debug

# 3. Override controller via CLI (e.g., run MPC on RPi 5 or PD in simulation)
python3 main.py --profile real --controller mpc --debug
python3 main.py --profile sim --controller pd --debug

# 4. Hardware-free mock run (no camera, Gazebo, or Pixhawk required)
python3 main.py --profile mock --gui --hud-mode full --dry-run-mavlink
```

### Operator Controls

- **Lock onto a person:** Left-click directly on a detected person in the OpenCV window (`--sim`) or in the web dashboard at `http://<RPi-IP>:5000` (`--real`).
- **GUI Hotkeys (`--sim` / `--gui`):** `r` reset target (Hover) · `h` cycle HUD mode (`full` / `minimal` / `off`) · `d` toggle live debug metrics overlay · `q` safe exit.
- **Safe Shutdown:** Press `q` (GUI) or `Ctrl+C` once. The system automatically sends zero-velocity hover commands, releases RC override (if active), and flushes `frames.csv`, `steps.csv`, and `report.txt` to `logs/<timestamp>/` when `--debug` is enabled.

### Analysis & System Identification Tools

```bash
# Identify Tricopter yaw plant model (K, wn, zeta, delay_s) for MPC tuning from a flight log
python3 tools/identify_yaw_model.py logs/20261201_140748/frames.csv

# Generate flight performance figures and summary metrics
python3 tools/plot_flight_report.py logs/20261201_140748 logs/20261201_141300

# Read ArduPilot yaw controller parameters directly from Pixhawk / SITL
python3 tools/read_fc_yaw_params.py --conn /dev/ttyAMA0 --baud 921600
```

---

## Configuration Profiles

Configuration is merged in order: `config/common.yaml` → `config/<profile>.yaml` → CLI overrides.

| Parameter | `raspberry_pi.yaml` (`--real`) | `simulation.yaml` (`--sim`) |
| :--- | :--- | :--- |
| **Camera / Frame** | IMX708 `640×360` @ 20 FPS, `66°` HFOV, `queue: false` | Gazebo `640×480` @ 30 FPS, `80°` HFOV |
| **Detector (NCNN)** | `imgsz: 416`, `ncnn_threads: 2` (anti-brownout) | `imgsz: 640`, `ncnn_threads: 4` |
| **Outer-Loop Controller** | `pd` (`yaw_kp: 0.13`, `yaw_ff: 0.50`, `max: 35°/s`) | `mpc` (`YawMPC` + `DistanceMPC`, `max: 40°/s`) |
| **Longitudinal (`vx`)** | `min_vx: 0.15`, `max_vx: 1.2` m/s *(set `0.0` for yaw-only)* | `min_vx: 0.15`, `max_vx: 1.0` m/s |
| **MAVLink Connection** | UART `/dev/ttyAMA0` @ `921600` baud | UDP `udpin:0.0.0.0:14550` |
| **UI & Debug Logging** | Headless + Flask `:5000`, `hud: minimal`, `guided_only: true` | OpenCV GUI, `hud: full`, `guided_only: false` |

> **Flight Safety Note:** For initial yaw-only flight tests on real hardware, set `min_vx: 0.0` and `max_vx: 0.0` under `tracker:` in `config/raspberry_pi.yaml` before enabling forward/backward distance tracking, and identify your airframe's yaw model with `tools/identify_yaw_model.py` before switching real flight to `--controller mpc`.

---

## Testing & Verification

All regression suites run completely offline without Gazebo or flight hardware:

```bash
python3 tests/test_ego_motion.py
python3 tests/test_bytetrack_ego.py
python3 tests/test_tracker_states.py
python3 tests/test_yaw_mpc.py
python3 tests/sim_yaw_loop.py
python3 tests/test_sim_fixes.py
python3 src/config_loader.py
```

---

## Measured Raspberry Pi 5 Performance

- **Real Flight Telemetry (`logs/20261201_140748`, `imgsz=640`, 69.3 s `GUIDED` flight):**
  - Tracking continuity: **100.0% `TRACK`** (630/630 locked frames), **0 lock losses**, **0 ID switches**, **1 unique ID**.
  - Telemetry sync: **50.0 Hz** `ATTITUDE` reception, `TIMESYNC` min RTT **1.84 ms**.
  - Capture-to-command latency: **114.3 ms** mean (`91.5 ms` inference + `22.5 ms` capture age).
- **Onboard Optimization Benchmarks (Raspberry Pi 5, `ncnn_threads=2`):**
  - Reducing `imgsz` from `640` → `416` cuts NCNN inference latency from **82.5 ms → 32.9 ms** (**12.1 → 30.4 infer FPS**), enabling sustained **18–20 FPS** control loops without increasing CPU thread count.
  - Pure-NumPy ADMM `YawMPC` solver executes in **~2.1 ms (P99)** on Raspberry Pi 5 ARM CPU.
