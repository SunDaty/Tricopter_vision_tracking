# Tricopter Vision Tracking

Real-time human detection, tracking, and autonomous visual servoing for an **ArduPilot / Pixhawk 6C Tricopter UAV**. One unified Python codebase runs on both **Gazebo + ArduPilot SITL** (simulation) and **Raspberry Pi 5 + Camera Module v3** (real flight) using YAML profiles.

- **Flight Test Videos (Google Drive):** [Watch Demo & Flight Tests](https://drive.google.com/drive/folders/1f2KwQeYLnMiEzKlcAUKzt038kGI_DWVC?usp=drive_link)
- **System Modules & Developer Reference:** [ARCHITECTURE.md](ARCHITECTURE.md)

---

## Overview

- **Perception:** Direct **YOLOv8n (NCNN FP16)** inference paired with **ByteTrack** and IMU-based ego-motion compensation (world-frame azimuth projection) + multi-cue target re-acquisition (`RE-ACQ`).
- **Control:** Dual outer-loop controllers over **MAVLink** — **PD + Target Velocity Feedforward** (default on RPi 5) and a pure-NumPy **Linear MPC** (`YawMPC` + `DistanceMPC` with bumpless `PD-FB` fallback).
- **Edge-Ready:** Low-latency IMX708 capture (`640×360`, hardware 180° flip, `queue: false`), anti-brownout CPU limits (`ncnn_threads: 2`, `imgsz: 416`), minimal HUD, and lazy-encoded Flask Web UI.

---

## Installation

```bash
git clone https://github.com/SunDaty/Tricopter_vision_tracking.git
cd Tricopter_vision_tracking
pip install -r requirements.txt
```

- **Raspberry Pi 5 (real flight):** Install `picamera2` via apt (create virtualenv with `--system-site-packages`):
  ```bash
  sudo apt update && sudo apt install -y python3-picamera2
  ```
- **Simulation (Gazebo + SITL):** Requires Gazebo Harmonic (`gz.transport13`) and ArduPilot SITL streaming on UDP `14550`.

---

## Usage & Controls

```bash
# Real flight on Raspberry Pi 5 + Pixhawk 6C (headless + Web UI at http://<RPi-IP>:5000)
python3 main.py --real
python3 main.py --real --debug

# Gazebo + ArduPilot SITL simulation (OpenCV window, MPC enabled)
python3 main.py --sim
python3 main.py --sim --debug

# Switch controller via CLI (e.g., MPC on RPi 5) or run hardware-free mock mode
python3 main.py --profile real --controller mpc --debug
python3 main.py --profile mock --gui --hud-mode full --dry-run-mavlink
```

**Operator actions:**
- **Lock target:** Left-click on a person in the OpenCV window (`--sim`) or web browser (`http://<RPi-IP>:5000`, `--real`).
- **Hotkeys (GUI):** `r` reset target (Hover) · `h` cycle HUD mode · `d` toggle debug overlay · `q` safe exit.
- **Safe stop:** Press `q` or `Ctrl+C` once to send zero-velocity Hover commands and save flight logs (`logs/<timestamp>/` with `--debug`).

---

## Results

- **Real Flight Validation (`logs/20261201_140748`, 69.3 s `GUIDED` flight on RPi 5):**
  - **100.0% `TRACK` continuity** (630/630 locked frames), **0 lock losses**, **0 ID switches**, **1 unique ID**.
  - **50.0 Hz** `ATTITUDE` telemetry reception with **1.84 ms** `TIMESYNC` min RTT.
- **Onboard Speed Optimization (Raspberry Pi 5, `ncnn_threads=2`):**
  - Switching NCNN input from `640` → `416` reduced inference latency from **82.5 ms → 32.9 ms** (**12.1 → 30.4 infer FPS**), enabling **18–20 FPS** closed-loop tracking with lower CPU load.
  - Pure-NumPy ADMM `YawMPC` runs in **~2.1 ms (P99)** on RPi 5 and reduces closed-loop moving-target RMSE by **>2×** in simulation (`11.5° → 4.4°`).

---

## Future Work & Extensions

- **Real-Flight MPC Deployment:** Tune ArduPilot inner-loop yaw PID / tail-servo mechanics to suppress the ~0.94 Hz airframe yaw oscillation, then deploy the identified plant model (`tools/identify_yaw_model.py`) with `--controller mpc` outdoors.
- **Metric Depth Estimation:** Replace monocular bbox-height distance proxy with stereo vision, depth camera, or 1D LiDAR for pitch-invariant longitudinal control (`vx`).
- **Obstacle Avoidance & Safety:** Add forward obstacle sensing and geofencing for autonomous outdoor following in cluttered environments.
- **Smarter Target Selection:** Support Re-ID embeddings or gesture/mobile-app target selection for crowded scenes.
