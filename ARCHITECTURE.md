# System Architecture & Module Reference

Concise technical guide for understanding, maintaining, and extending `Tricopter_vision_tracking` (both human developers and AI agents).

---

## 1. Runtime Dataflow

```text
Camera (t_capture) ──► YawHistory.yaw_at(t_capture) ──► HumanDetector (YOLOv8n NCNN + Ego-Motion ByteTrack)
                                                               │
MAVLink Reader (50 Hz ATTITUDE, TIMESYNC, HEARTBEAT) ──────────┼──► TargetTracker (State Machine + PD/FF or Linear MPC)
                                                               │           │
                                                               ▼           ▼
                                            DebugMetrics (GUIDED CSV)   MAVLinkClient (Body-NED vx + yaw_rate)
                                            Visualizer + WebServer (lazy MJPEG on :5000 / OpenCV GUI)
```

- **Entrypoint:** `main.py` routes `--real` → `src/real_app.py` (`raspberry_pi.yaml`), `--sim` → `src/sim_app.py` (`simulation.yaml`), and legacy/override flags (`--profile`, `--controller`, `--dry-run-mavlink`, ...) → `src/main_tracker.py`.
- **Config layering (`src/config_loader.py`):** Recursive deep merge `config/common.yaml` → `config/<profile>.yaml` → CLI `overrides`.

---

## 2. Core Modules (`src/`)

| File | Responsibility | Key Interfaces / Behavior |
| :--- | :--- | :--- |
| `main_tracker.py` | Main orchestration loop (`DroneTrackerApp`) | Wires camera, detector, tracker, MAVLink, metrics, visualizer, and web server. Keeps `_latest_frame` clean (no in-place HUD overwrite) and resets controllers + toggles `guided_only` logging on `GUIDED` transitions. |
| `config_loader.py` | Layered YAML loader | `load_config(profile, overrides)` supports aliases `real→raspberry_pi`, `sim→simulation`, `mock`. |
| `camera.py` | Unified camera abstraction (`BaseCamera`) | `PiCameraV3` (Picamera2 IMX708 `2304×1296` binned → `640×360`, hardware `Transform` 180° flip, `queue=False`, `capture_timeout`), `GazeboCamera` (`gz.transport13`, RGB8/RGBA8), `MockCamera`. Every subclass updates `last_capture_time`. |
| `ego_motion.py` | Geometry & yaw time-series | `YawHistory` (thread-safe unwrapped yaw/yawspeed buffer, ignores out-of-order timestamps, linear interpolation + max `0.12 s` extrapolation, `latest_rate()`). `BearingProjector` maps pixel `x` ↔ world bearing via `hfov`. |
| `detector.py` | Person detection & ego-motion MOT | Direct `ncnn.Net` (`models/yolov8n_ncnn_model`, FP16, `lightmode`, supports 144-ch DFL & 84-ch outputs) + `sv.ByteTrack` (`conf=0.20`, `act=0.45`). Projects bboxes to world bearing using `psi_capture` before ByteTrack update. |
| `tracker.py` | Target state machine & control dispatch | `IDLE → TRACK → COAST → SEARCH_HOLD → IDLE`. Multi-cue `RE-ACQ` (bearing, bbox height ratio, HSV torso histogram, single-person fallback, `_coexisting_ids` TTL + `grace_s=0.08 s`). Supports `pd` (latency-comp + `yaw_ff` velocity feedforward + smooth `vx` with `0 ≤ min_vx ≤ max_vx` clamp & Yaw-Priority) and `mpc` (with bumpless `PD-FB` fallback). |
| `controller.py` | Low-level control primitives | `ControlCommand(vx, vy, vz, yaw_rate)`, `PIDController` (soft deadband), `HysteresisDeadband`, `SlewRateLimiter`. |
| `mpc.py` | Outer-loop Linear MPC (pure NumPy) | `BoxQPSolver` (ADMM with one-time KKT factorization), `YawMPC` (2nd-order delayed plant + Luenberger observer + `omega_p` feedforward), `DistanceMPC` (asymmetric accel/decel + Yaw-Priority). |
| `mavlink_client.py` | ArduPilot / Pixhawk 6C I/O | Sends `guided_vel`, `guided_nogps` (blocked if `nogps_thrust <= 0`), or `rc_override` (auto-released on `IDLE`). Background thread reads `ATTITUDE` (50 Hz + rate watchdog), `TIMESYNC` (`ClockSync`), and `HEARTBEAT` (`is_armed`, `flight_mode`, `is_guided`). |
| `metrics.py` | Telemetry & performance logger | `ClockSync`, `IdQualityMonitor`, `YawStepAnalyzer`, `CmdResponseTracker`, `DebugMetrics`. Supports `guided_only` recording (`set_recording()`) and writes `frames.csv` (including `ctrl_mode`, `mpc_ms`, `flight_mode`), `steps.csv`, and `report.txt`. |
| `visualizer.py` | HUD rendering (`TrackingVisualizer`) | `full` mode (deadband lines, velocity bars, debug panel, `[MPC]` solve time) and zero-overhead `minimal` mode (`[GUIDED REC]`, `[MPC]` tag). |
| `web_server.py` | Flask MJPEG dashboard | Serves live stream on `:5000`, click-to-lock & reset endpoints; encodes JPEG lazily only when `active_clients > 0`. |

---

## 3. Configs, Tools & Tests

- **`config/`:**
  - `common.yaml`: Safe base defaults (`controller: pd`, `min_vx/max_vx: 0`, MPC default gains, `metrics.guided_only: false`).
  - `raspberry_pi.yaml`: RPi 5 flight settings (`640×360`, `imgsz: 416`, `ncnn_threads: 2`, `controller: pd`, `yaw_kp: 0.13`, `yaw_ff: 0.50`, `max_yaw_rate: 35°/s`, `min_vx: 0.15`, `max_vx: 1.2`, `target_fps: 20`, `hud_mode: minimal`, `guided_only: true`).
  - `simulation.yaml`: Gazebo settings (`640×480`, `hfov: 80°`, `imgsz: 640`, `ncnn_threads: 4`, `controller: mpc`, `hud_mode: full`).
  - `mock.yaml`: Dry-run MAVLink + `MockCamera` for laptop/CI testing.
- **`tools/`:**
  - `identify_yaw_model.py`: Fits `(K, wn, zeta, delay_s)` from `logs/*/frames.csv` for `tracker.mpc.model`.
  - `plot_flight_report.py`: Generates English flight telemetry charts & pooled multi-flight summaries.
  - `read_fc_yaw_params.py`: Queries ArduPilot yaw PID/rate parameters over MAVLink.
- **`tests/`:** Offline regression tests covering geometry, ByteTrack ego-motion, tracker states/RE-ACQ, MPC QP/fallback, closed-loop yaw simulation, and RPi/Sim/Safety invariants.

---

## 4. Non-Negotiable Engineering Invariants

1. **RPi 5 Anti-Brownout:** Keep `cv2.setNumThreads(1)` in `src/detector.py`, `ncnn_threads: 2`, `hud_mode: minimal`, `terminal_log_interval: 0.0` in `raspberry_pi.yaml`, and lazy JPEG encoding in `web_server.py`. Put heavy settings only in `simulation.yaml`.
2. **Lazy Hardware Imports:** Never move `picamera2`, `gz.transport13`, or `TrackingWebServer` (Flask) to module top-level imports.
3. **Flight Safety:** Always call `reset_controllers_on_mode_entry()` upon entering `GUIDED`, block `guided_nogps` when `nogps_thrust <= 0`, clamp `0 <= min_vx <= max_vx`, and call `mavlink.close()` on exit to hover-stop and flush logs.
4. **YAML Backward Compatibility:** Keep core keys (`yaw_kp`, `yaw_kd`, `yaw_deadband_px`, `max_yaw_rate`, `min_vx`, `max_vx`) intact; give any new parameters safe defaults.

---

## 5. Verification Before Committing

```bash
python3 tests/test_ego_motion.py
python3 tests/test_bytetrack_ego.py
python3 tests/test_tracker_states.py
python3 tests/test_yaw_mpc.py      # Note: P99 speed check (<2.0 ms) targets x86; RPi 5 measures ~2.1 ms
python3 tests/sim_yaw_loop.py
python3 tests/test_sim_fixes.py
python3 src/config_loader.py
```
