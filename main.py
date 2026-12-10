#!/usr/bin/env python3
"""
Điểm chạy thống nhất cho hệ thống Tricopter Vision Tracking:
    python3 main.py --sim             # Chạy mô phỏng Gazebo + ArduPilot SITL
    python3 main.py --sim --debug     # Chạy mô phỏng + ghi log đo đạc (logs/)
    python3 main.py --real            # Chạy thực tế Raspberry Pi 5 + Pixhawk 6C
    python3 main.py --real --debug    # Chạy thực tế + ghi log đo đạc (logs/)

Mọi tham số riêng biệt được tách sạch trong:
    - Mô phỏng : config/simulation.yaml  -> src/sim_app.py
    - Thực tế  : config/raspberry_pi.yaml -> src/real_app.py
"""
import argparse
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# Các cờ cũ giữ tương thích ngược cho script bên RPi 5 / mock test
_LEGACY_FLAGS = {
    "--profile", "--mode", "--mavlink", "--baud", "--control-method",
    "--topic", "--imgsz", "--camera-fps", "--target-fps", "--no-rotate",
    "--auto-lock", "--no-auto-lock", "--lost-timeout", "--headless", "--gui",
    "--web", "--no-web", "--port", "--hud-mode", "--no-ego-comp",
    "--no-latency-comp", "--debug-dir", "--hfov", "--dry-run-mavlink",
    "--controller",
}


def main():
    raw_args = sys.argv[1:]
    if any(arg.split("=")[0] in _LEGACY_FLAGS for arg in raw_args):
        from main_tracker import main as legacy_main
        legacy_main()
        return

    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Tricopter Vision Tracking — chọn chế độ chạy thực tế (--real) hoặc mô phỏng (--sim).",
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--real",
        action="store_true",
        help="Chạy trên phần cứng thực tế (Raspberry Pi 5 + Camera v3 + Pixhawk 6C)",
    )
    mode_group.add_argument(
        "--sim",
        action="store_true",
        help="Chạy trên môi trường mô phỏng (Gazebo + ArduPilot SITL)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Bật đo đạc metrics và lưu frames.csv, steps.csv, report.txt vào logs/",
    )

    args = parser.parse_args()
    if args.sim:
        from sim_app import run_simulation
        run_simulation(debug=args.debug)
    else:
        from real_app import run_real
        run_real(debug=args.debug)


if __name__ == "__main__":
    main()
