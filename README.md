# Tricopter Person Detection & Tracking

## Giới thiệu dự án

Hệ thống nhận diện và bám theo mục tiêu (con người) theo thời gian thực dành cho **UAV Tricopter (ArduPilot / Pixhawk 6C)**. Mã nguồn được thiết kế dùng chung giữa môi trường **mô phỏng (Gazebo + SITL)** và **bay thực tế (Raspberry Pi 5 + Camera Module v3)**, chỉ thay đổi cấu hình qua tệp YAML.

- **Nhận diện & bám mục tiêu:** Sử dụng **YOLOv8n (NCNN)** kết hợp **ByteTrack** có bù chuyển động quay của camera (*Ego-Motion Compensation*) và tự động bắt lại mục tiêu khi mất dấu tạm thời.
- **Điều khiển UAV:** Giao tiếp với ArduPilot/Pixhawk 6C qua **MAVLink**, hỗ trợ bộ điều khiển **Linear MPC** vòng ngoài (kèm cơ chế tự động fallback về **PD** khi thiếu telemetry) và đọc `ATTITUDE`/`HEARTBEAT` để đảm bảo an toàn.
- **Giám sát & tương tác:** Hỗ trợ xem trực tiếp và click chọn mục tiêu qua cửa sổ **OpenCV** (khi mô phỏng) hoặc **Web Dashboard Flask** (khi chạy trên Raspberry Pi 5).

---

## Cấu trúc dự án

```text
pbl6_tricopter_vision/
├── main.py         # Điểm khởi chạy chính (--sim | --real | --debug)
├── config/         # Cấu hình YAML cho từng môi trường (common, simulation, raspberry_pi, mock)
├── models/         # Trọng số mô hình YOLOv8n (PyTorch & NCNN)
├── src/            # Mã nguồn chính (camera, detector, tracker, điều khiển MAVLink, web/HUD)
├── tests/          # Bộ kiểm thử thuật toán
├── tools/          # Công cụ hỗ trợ đọc tham số mạch bay
└── requirements.txt
```

---

## Cài đặt & Sử dụng

### 1. Cài đặt thư viện
```bash
pip install -r requirements.txt
```
> Trên **Raspberry Pi 5**, cài thêm `picamera2` qua gói hệ thống: `sudo apt install -y python3-picamera2` (nếu dùng virtualenv, tạo với cờ `--system-site-packages`).

### 2. Khởi chạy hệ thống
```bash
# Chạy mô phỏng Gazebo + ArduPilot SITL (cửa sổ OpenCV)
python3 main.py --sim
python3 main.py --sim --debug

# Chạy thực tế trên Raspberry Pi 5 + Pixhawk 6C (Headless + Web Flask port 5000)
python3 main.py --real
python3 main.py --real --debug

# Chạy thử không cần Gazebo hay phần cứng thật
python3 main.py --profile mock --gui --hud-mode full --dry-run-mavlink
```

### 3. Thao tác vận hành
- **Chọn mục tiêu:** Click chuột trái vào người trên cửa sổ OpenCV (mô phỏng) hoặc trên giao diện web `http://<IP_RPi>:5000` (thực tế).
- **Dừng an toàn:** Nhấn phím `q` (GUI) hoặc `Ctrl + C` 1 lần để gửi lệnh dừng Hover và lưu log đánh giá vào `logs/` (khi chạy kèm `--debug`).

> **Lưu ý cấu hình:** Trục tiến/lùi (`min_vx`, `max_vx`) mặc định đặt bằng `0` trong `config/` để ưu tiên an toàn khi kiểm thử góc quay Yaw; có thể chỉnh trực tiếp trong `config/simulation.yaml` hoặc `config/raspberry_pi.yaml`.
