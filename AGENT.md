# AGENT.md — Hướng dẫn làm việc trên mã nguồn `pbl6_tricopter_vision`

Tệp này quy định cấu trúc, bất biến kỹ thuật và ràng buộc an toàn rút trực tiếp từ mã nguồn để tránh phá vỡ một trong hai môi trường **Raspberry Pi 5 (bay thực tế)** và **Laptop (mô phỏng Gazebo + SITL)**.

---

## 1. Điểm vào & Cấu hình phân tầng

- **Entrypoint:** `main.py`
  - Chế độ chuẩn: `python3 main.py --sim [--debug]` (`src/sim_app.py` → `config/simulation.yaml`) và `python3 main.py --real [--debug]` (`src/real_app.py` → `config/raspberry_pi.yaml`).
  - Giữ nguyên `_LEGACY_FLAGS` trong `main.py` để tương thích ngược với các script cũ (`--profile`, `--mode`, `--dry-run-mavlink`, ...).
- **Nạp cấu hình (`src/config_loader.py`):** Gộp đệ quy theo thứ tự ưu tiên `config/common.yaml` → `config/<profile>.yaml` → `overrides` từ CLI/code.
- **Tách biệt 2 profile:**
  - `raspberry_pi.yaml`: `PiCameraV3` (`640×480 @ 20 FPS`, `hfov: 66°`, `rotate_180: true`, `af_mode: manual 0.3D`, `ae_exposure_mode: short`), `ncnn_threads: 2`, `hud_mode: minimal`, `headless: true`, Flask Web `:5000`, UART `/dev/ttyAMA0 @ 921600`, `min_vx/max_vx: 0.0`.
  - `simulation.yaml`: `GazeboCamera` (`/camera/image_raw`, `30 FPS`, `hfov: 80°`), `ncnn_threads: 4`, `hud_mode: full`, OpenCV GUI (`headless: false`, `web.enabled: false`), UDP `udpin:0.0.0.0:14550`.

---

## 2. Hợp đồng & Bất biến giữa các Module (`src/`)

- **`camera.py`:** Mọi lớp con `BaseCamera` phải cập nhật `last_capture_time = time.monotonic()` khi trả về frame. `GazeboCamera` hỗ trợ cả `RGB8` và `RGBA8`, giải phóng subscription trong `stop()`.
- **`ego_motion.py`:** `YawHistory` (thread-safe) tự unwrap qua biên `±π`, bỏ qua gói out-of-order (`t <= last_t`), nội suy tuyến tính và giới hạn ngoại suy tối đa `0.12 s`. `BearingProjector` ánh xạ thuận–nghịch pixel ↔ góc phương vị theo `hfov`.
- **`detector.py`:** Dùng NCNN (`models/yolov8n_ncnn_model`, `FP16`, `lightmode`) + `sv.ByteTrack` (`conf_thresh: 0.20`, `track_activation_threshold: 0.45`). Khi có `psi_cap`, chiếu bbox sang hệ phương vị thế giới trước khi cập nhật ByteTrack; nếu `psi_cap` rớt `None` tạm thời phải giữ nhất quán hệ tọa độ.
- **`tracker.py` & `controller.py`:**
  - Máy trạng thái: `IDLE → TRACK → COAST → SEARCH_HOLD → IDLE`.
  - `RE-ACQ`: dùng `_coexisting_ids` có TTL = `lost_timeout` và `grace_s = 0.08 s` để tránh nhảy ping-pong ID; khớp mục tiêu theo phương vị thế giới, tỉ lệ chiều cao bbox, histogram HSV vùng thân và fallback khi khung hình chỉ có 1 người.
  - Re-anchor `_theta_target` và reset `_omega_person` khi `psi_capture` chuyển giữa `None` và giá trị hợp lệ.
  - Điều khiển Yaw: bù độ trễ bằng `yaw_now - yaw_cap`, `HysteresisDeadband (15 / 26 px)`, `SlewRateLimiter (60°/s²)`.
  - Điều khiển Vx: lọc `Median-3 + EMA`, phanh mượt theo `max_vx_decel` khi vào `COAST/SEARCH_HOLD`, giảm `vx` tiến khi lệch ngang lớn (*Yaw-Priority Scaling*).
- **`mpc.py`:** Solver QP ADMM thuần NumPy (`BoxQPSolver` tiền phân rã KKT một lần), gồm `YawMPC` (mô hình bậc 2 có trễ + quan sát viên Luenberger + bù trước `omega_p`) và `DistanceMPC` (ràng buộc bất đối xứng + Yaw-Priority). Khi `controller: mpc` mà thiếu/cũ telemetry (`ATTITUDE`/`yawspeed_now`) hoặc QP không hội tụ, `TargetTracker` tự động fallback mượt sang `PD-FB`.
- **`mavlink_client.py`:** Hỗ trợ `guided_vel`, `guided_nogps`, `rc_override`. Luồng nền đọc `ATTITUDE` (50 Hz, có watchdog tự gửi lại `MAV_CMD_SET_MESSAGE_INTERVAL` nếu tần số nhận giảm), `TIMESYNC` (cập nhật `ClockSync`, tự xả mẫu cũ khi offset trôi `> 50 ms`) và `HEARTBEAT` (`is_armed`, `flight_mode`, `is_guided`).
- **`main_tracker.py` & `web_server.py`:**
  - Giữ `self._latest_frame` sạch (không vẽ HUD đè in-place lên frame gốc dùng tính histogram `RE-ACQ`); chỉ `frame.copy()` sang `display_frame` khi `need_draw=True`.
  - `TrackingWebServer` chỉ nén JPEG khi `active_clients > 0`.

---

## 3. Ràng buộc cứng (KHÔNG được phá vỡ)

1. **Chống sụt áp Raspberry Pi 5 (Anti-Brownout):** Giữ nguyên `cv2.setNumThreads(1)` trong `src/detector.py`, `ncnn_threads: 2`, `hud_mode: minimal`, `terminal_log_interval: 0.0` trong `common.yaml` / `raspberry_pi.yaml`, và lazy JPEG encoding trong `web_server.py`. Mọi tăng tải cho máy mạnh chỉ đặt trong `config/simulation.yaml`.
2. **Lazy Import bắt buộc:** Không đưa `picamera2`, `gz.transport13`, hoặc `TrackingWebServer` (Flask) lên top-level import — Laptop và RPi 5 dùng chung repo mà không cài thư viện phần cứng của nhau.
3. **An toàn bay thực tế:**
   - Giữ `controller: pd` và `min_vx: 0`, `max_vx: 0` trong `common.yaml` và `raspberry_pi.yaml` cho tới khi đã nhận dạng mô hình (`tools/identify_yaw_model.py`) và nghiệm thu bay thật (`simulation.yaml` dùng `controller: mpc`).
   - Reset `yaw_slew` khi vừa chuyển vào `GUIDED`; chặn gửi `guided_nogps` nếu `nogps_thrust <= 0`; nhả `rc_override` (`65535`) khi `IDLE`.
   - Khi thoát (`q` hoặc `Ctrl+C`), luôn gọi `mavlink.close()` để gửi lệnh dừng Hover và xả đầy đủ `frames.csv`, `steps.csv`, `report.txt`.
4. **Tương thích ngược YAML:** Giữ nguyên tên các khóa cốt lõi (`yaw_kp`, `yaw_kd`, `yaw_deadband_px`, `max_yaw_rate`, `min_vx`, `max_vx`). Tham số mới phải có giá trị mặc định an toàn.
5. **Phạm vi Git:** Không stage hoặc push thư mục cục bộ `Thuyết minh/` và tệp `AGENTS_REPORT.md` lên GitHub.

---

## 4. Kiểm thử bắt buộc trước khi Commit / Push

Chạy toàn bộ 5 bộ kiểm thử hồi quy (không cần Gazebo hay phần cứng thật) và đảm bảo đều `PASS`:

```bash
python3 tests/test_ego_motion.py
python3 tests/test_bytetrack_ego.py
python3 tests/test_tracker_states.py
python3 tests/test_yaw_mpc.py
python3 tests/sim_yaw_loop.py
python3 tests/test_sim_fixes.py
```

Nếu sửa đường khởi chạy hoặc nạp cấu hình, kiểm tra thêm:
```bash
python3 src/config_loader.py
python3 main.py --sim --help
```
