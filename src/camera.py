# src/camera.py
import argparse
import threading
import time
from typing import Optional
import cv2
import numpy as np


class BaseCamera:
    """Giao diện chuẩn cho mọi nguồn Camera (Gazebo Sim, Raspberry Pi Camera v3, Mock)."""
    last_capture_time: Optional[float] = None  # monotonic (s) lúc ảnh được chụp/nhận

    def start(self):
        pass

    def read_frame(self) -> Optional[np.ndarray]:
        raise NotImplementedError

    def stop(self):
        pass


class GazeboCamera(BaseCamera):
    """
    Nguồn nhận ảnh từ Gazebo Transport (dùng trong chế độ mô phỏng --mode sim).
    Import thư viện gz.transport13 bên trong hàm start() để khi chạy trên Raspberry Pi 5 không cần cài Gazebo.
    """
    def __init__(self, topic: str = "/camera/image_raw", width: int = 640, height: int = 480):
        self.topic = topic
        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._has_new_frame = False
        self._latest_ts: Optional[float] = None
        self._gz_node = None
        self._warned_format = False

    def start(self):
        try:
            from gz.transport13 import Node
            from gz.msgs10.image_pb2 import Image
        except ImportError as exc:
            raise RuntimeError(
                "Không tìm thấy thư viện gz.transport13. "
                "Nếu đang chạy trên Raspberry Pi 5, hãy dùng '--real'."
            ) from exc

        self._gz_node = Node()
        if not self._gz_node.subscribe(Image, self.topic, self._on_image):
            raise RuntimeError(f"Không thể subscribe vào topic Gazebo: {self.topic}")
        print(f"[*] [GazeboCamera] Đã đăng ký nhận luồng camera từ topic: {self.topic}")

    def _on_image(self, msg):
        h, w = int(msg.height), int(msg.width)
        data_len = len(msg.data)
        if h <= 0 or w <= 0:
            return
        if data_len == h * w * 3:
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            frame_bgr = cv2.cvtColor(buf.reshape((h, w, 3)), cv2.COLOR_RGB2BGR)
        elif data_len == h * w * 4:
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            frame_bgr = cv2.cvtColor(buf.reshape((h, w, 4)), cv2.COLOR_RGBA2BGR)
        else:
            if not self._warned_format:
                print(
                    f"[!] [GazeboCamera] Định dạng ảnh không hỗ trợ: {w}x{h}, "
                    f"len={data_len} bytes (kỳ vọng RGB8={h * w * 3} hoặc RGBA8={h * w * 4})."
                )
                self._warned_format = True
            return
        with self._lock:
            self._latest_frame = frame_bgr
            self._latest_ts = time.monotonic()
            self._has_new_frame = True

    def read_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if not self._has_new_frame or self._latest_frame is None:
                return None
            frame = self._latest_frame.copy()
            self.last_capture_time = self._latest_ts
            self._has_new_frame = False
        if (frame.shape[1], frame.shape[0]) != (self.width, self.height):
            frame = cv2.resize(frame, (self.width, self.height))
        return frame

    def stop(self):
        if self._gz_node is not None:
            try:
                self._gz_node.unsubscribe(self.topic)
            except Exception:
                pass
            self._gz_node = None


class PiCameraV3(BaseCamera):
    """
    Nguồn nhận ảnh trực tiếp từ Raspberry Pi Camera Module v3 (IMX708) trên Raspberry Pi 5
    sử dụng thư viện Picamera2 (libcamera).
    Mặc định khóa nét cố định (AF Manual) và phơi sáng tốc độ cao (AE Short) để giảm motion blur.
    """
    _AF_MODE_MAP = {"manual": 0, "auto": 1, "continuous": 2}
    _AE_MODE_MAP = {"normal": 0, "short": 1, "long": 2}

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 20,
        buffer_count: int = 2,
        rotate_180: bool = True,
        ae_exposure_mode: str = "short",
        af_mode: str = "manual",
        lens_position: float = 0.3,
        sensor_size: Optional[tuple[int, int]] = (2304, 1296),
        queue: bool = False,
        capture_timeout: Optional[float] = 0.5,
    ):
        self.width = width
        self.height = height
        self.fps = fps
        self.buffer_count = buffer_count
        self.rotate_180 = rotate_180
        self.ae_exposure_mode = str(ae_exposure_mode).lower()
        self.af_mode = str(af_mode).lower()
        self.lens_position = float(lens_position)
        self.sensor_size = (
            (int(sensor_size[0]), int(sensor_size[1])) if sensor_size is not None else None
        )
        self.queue = bool(queue)
        self.capture_timeout = (
            max(0.05, float(capture_timeout)) if capture_timeout is not None else None
        )
        self._picam2 = None
        self._hw_rotated = False
        self._pending_job = None
        self._last_timeout_warn = 0.0

    def start(self):
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError(
                "Không tìm thấy thư viện 'picamera2'. "
                "Trên Raspberry Pi 5, cài đặt bằng lệnh: sudo apt install -y python3-picamera2"
            ) from exc

        self._picam2 = Picamera2()
        cfg_kwargs = {
            "main": {"size": (self.width, self.height), "format": "RGB888"},
            "controls": {"FrameRate": self.fps},
            "buffer_count": self.buffer_count,
            "queue": self.queue,
        }
        if self.sensor_size is not None:
            cfg_kwargs["sensor"] = {"output_size": self.sensor_size}

        self._hw_rotated = False
        if self.rotate_180:
            try:
                from libcamera import Transform

                cfg_kwargs["transform"] = Transform(hflip=1, vflip=1)
                self._hw_rotated = True
            except Exception as exc:
                print(
                    f"[!] [PiCameraV3] Không dùng được hardware Transform, chuyển về xoay CPU: {exc}"
                )

        config = self._picam2.create_video_configuration(**cfg_kwargs)
        self._picam2.configure(config)
        self._picam2.start()

        # Thiết lập lấy nét (mặc định Manual + LensPosition cố định tránh AF hunting khi quay yaw)
        af_val = self._AF_MODE_MAP.get(self.af_mode, 0)
        af_ctrl = {"AfMode": af_val}
        if af_val == 0:
            af_ctrl["LensPosition"] = self.lens_position
        try:
            self._picam2.set_controls(af_ctrl)
        except Exception as exc:
            print(f"[!] [PiCameraV3] Không đặt được AF controls ({af_ctrl}): {exc}")

        # Thiết lập chế độ phơi sáng (mặc định Short ưu tiên màn trập nhanh giảm nhòe chuyển động)
        ae_val = self._AE_MODE_MAP.get(self.ae_exposure_mode, 1)
        try:
            self._picam2.set_controls({"AeExposureMode": ae_val})
        except Exception as exc:
            print(f"[!] [PiCameraV3] Không đặt được AeExposureMode={ae_val}: {exc}")

        af_desc = (
            f"manual(lens={self.lens_position:.2f}D)"
            if af_val == 0
            else self.af_mode
        )
        resolved_sensor = self._picam2.camera_configuration().get("sensor", {}).get("output_size")
        rot_desc = "hw-180" if self._hw_rotated else ("cpu-180" if self.rotate_180 else "off")
        print(
            f"[*] [PiCameraV3] Đã khởi động Camera Module v3 "
            f"({self.width}x{self.height} @ {self.fps}fps, sensor={resolved_sensor}, "
            f"queue={self.queue}, rot={rot_desc}, AF={af_desc}, AE={self.ae_exposure_mode})"
        )

    def read_frame(self) -> Optional[np.ndarray]:
        if self._picam2 is None:
            return None
        if self.capture_timeout is not None:
            if self._pending_job is None:
                self._pending_job = self._picam2.capture_request(wait=False)
            try:
                request = self._picam2.wait(self._pending_job, timeout=self.capture_timeout)
                self._pending_job = None
            except TimeoutError:
                now_warn = time.monotonic()
                if now_warn - self._last_timeout_warn >= 2.0:
                    print(
                        f"[!] [PiCameraV3] Quá thời gian chờ khung hình ({self.capture_timeout:.2f}s) "
                        "— kiểm tra cáp CSI!"
                    )
                    self._last_timeout_warn = now_warn
                return None
        else:
            request = self._picam2.capture_request()

        try:
            frame = request.make_array("main")
            ts_ns = request.get_metadata().get("SensorTimestamp")
        finally:
            request.release()
        now = time.monotonic()
        self.last_capture_time = now
        if ts_ns is not None:
            # SensorTimestamp theo CLOCK_BOOTTIME -> quy về monotonic
            try:
                off = time.monotonic_ns() - time.clock_gettime_ns(time.CLOCK_BOOTTIME)
                cap = (ts_ns + off) / 1e9
                if 0.0 <= now - cap < 1.0:
                    self.last_capture_time = cap
            except Exception:
                pass
        if frame is None:
            return None
        if (frame.shape[1], frame.shape[0]) != (self.width, self.height):
            frame = cv2.resize(frame, (self.width, self.height))
        if self.rotate_180 and not self._hw_rotated:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        return frame if frame.flags["C_CONTIGUOUS"] else np.ascontiguousarray(frame)

    def stop(self):
        self._pending_job = None
        if self._picam2 is not None:
            self._picam2.stop()
            self._picam2.close()
            self._picam2 = None


class MockCamera(BaseCamera):
    """Camera giả lập có người di chuyển để kiểm thử nhanh không cần phần cứng."""
    def __init__(self, width: int = 640, height: int = 480):
        self.width = width
        self.height = height
        self._step = 0

    def start(self):
        print(f"[*] [MockCamera] Đã khởi tạo camera giả lập ({self.width}x{self.height})")

    def read_frame(self) -> Optional[np.ndarray]:
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.last_capture_time = time.monotonic()
        cx = int(self.width / 2 + 120 * np.sin(self._step * 0.1))
        self._step += 1
        cv2.rectangle(frame, (cx - 40, 140), (cx + 40, 360), (200, 200, 200), -1)
        return frame


def create_camera(
    mode: str = "real",
    image_topic: str = "/camera/image_raw",
    width: int = 640,
    height: int = 480,
    fps: int = 20,
    buffer_count: int = 2,
    rotate_180: bool = True,
    ae_exposure_mode: str = "short",
    af_mode: str = "manual",
    lens_position: float = 0.3,
    sensor_size: Optional[tuple[int, int]] = (2304, 1296),
    queue: bool = False,
    capture_timeout: Optional[float] = 0.5,
) -> BaseCamera:
    """Khởi tạo nguồn camera theo chế độ ('sim', 'real', hoặc 'mock')."""
    mode = mode.lower()
    if mode == "sim":
        return GazeboCamera(topic=image_topic, width=width, height=height)
    elif mode == "real":
        return PiCameraV3(
            width=width,
            height=height,
            fps=fps,
            buffer_count=buffer_count,
            rotate_180=rotate_180,
            ae_exposure_mode=ae_exposure_mode,
            af_mode=af_mode,
            lens_position=lens_position,
            sensor_size=sensor_size,
            queue=queue,
            capture_timeout=capture_timeout,
        )
    elif mode == "mock":
        return MockCamera(width=width, height=height)
    else:
        raise ValueError(f"Chế độ camera không hợp lệ: {mode}. Chọn 'sim', 'real' hoặc 'mock'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kiểm thử độc lập Module Camera")
    parser.add_argument("--mode", choices=["sim", "real", "mock"], default="real")
    parser.add_argument("--topic", default="/camera/image_raw")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--no-rotate", action="store_true", help="Không xoay ảnh 180 độ cho PiCameraV3")
    parser.add_argument("--test-mock", action="store_true", help="Chạy tự kiểm thử nhanh với MockCamera")
    args = parser.parse_args()

    print("=== Kiểm thử độc lập Module 2: camera.py ===")
    cam_mode = "mock" if args.test_mock else args.mode
    cam = create_camera(
        mode=cam_mode,
        image_topic=args.topic,
        fps=args.fps,
        rotate_180=not args.no_rotate,
    )
    cam.start()
    frame = cam.read_frame()
    assert frame is not None and frame.shape == (480, 640, 3)
    cam.stop()
    print(f"[PASS] Đọc frame thành công từ {cam.__class__.__name__}: shape={frame.shape}")
    print("=== Module camera.py hoạt động tốt! ===")
