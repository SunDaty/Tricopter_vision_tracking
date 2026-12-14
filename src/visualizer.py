# src/visualizer.py
from dataclasses import dataclass
import time
from typing import Optional
import cv2
import numpy as np

from detector import DetectedPerson


@dataclass
class TelemetryStats:
    """Thông số đo đạc thời gian thực để hiển thị lên HUD và Terminal."""
    fps: float = 0.0
    infer_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    locked_id: Optional[int] = None
    num_targets: int = 0
    error_x_px: Optional[float] = None
    ref_height_px: Optional[float] = None
    current_height_px: Optional[float] = None
    occlusion_elapsed_s: float = 0.0
    lost_timeout_s: float = 2.0
    yaw_rate_deg_s: float = 0.0
    vx_m_s: float = 0.0
    debug_lines: Optional[list] = None  # Các dòng thông số debug (từ metrics.DebugMetrics)
    state: str = "IDLE"                 # IDLE | TRACK | COAST | SEARCH_HOLD
    error_deg_now: Optional[float] = None
    reacquire_count: int = 0
    predicted_x_px: Optional[float] = None
    in_deadband: bool = False
    flight_mode: str = ""
    is_armed: bool = False
    ctrl_mode: str = "PD"
    mpc_solve_ms: float = 0.0
    is_recording: bool = False

class TrackingVisualizer:
    """
    Module hiển thị giao diện HUD trực quan và gọn nhẹ lên cửa sổ Camera:
    - hud_mode='minimal' (mặc định cho RPi 5): siêu nhẹ, không frame.copy()/addWeighted, chỉ vẽ bbox,
      đường tâm và 1 dòng trạng thái ngắn để chọn mục tiêu trên Flask mà không tốn CPU.
    - hud_mode='full' (mặc định cho Mô phỏng): vẽ đầy đủ 2 biên Hysteresis Deadband, trạng thái
      TRACK/COAST/HOLD, bảng Telemetry + bảng Debug.
    - hud_mode='off': tắt hoàn toàn việc vẽ HUD.
    """
    def __init__(
        self,
        frame_width: int = 640,
        frame_height: int = 480,
        yaw_deadband_px: float = 15.0,
        yaw_deadband_exit_px: Optional[float] = None,
        terminal_log_interval: float = 0.0,
        fps_alpha: float = 0.15,
        hud_mode: str = "minimal",
    ):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.center_x = int(frame_width / 2)
        self.center_y = int(frame_height / 2)
        self.yaw_deadband = int(round(yaw_deadband_px))
        self.yaw_deadband_exit = (
            max(self.yaw_deadband, int(round(yaw_deadband_exit_px)))
            if yaw_deadband_exit_px is not None
            else self.yaw_deadband
        )
        self.terminal_log_interval = float(terminal_log_interval)
        self.fps_alpha = fps_alpha
        mode = str(hud_mode).lower()
        self.hud_mode = mode if mode in ("minimal", "full", "off") else "minimal"

        self._prev_frame_time: Optional[float] = None
        self._smoothed_fps: float = 0.0
        self._last_terminal_log_time: float = 0.0

    def update_fps(self, now: Optional[float] = None) -> float:
        """Cập nhật chỉ số FPS mượt bằng EMA."""
        current_time = now if now is not None else time.monotonic()
        if self._prev_frame_time is not None:
            dt = current_time - self._prev_frame_time
            if dt > 1e-6:
                instant_fps = 1.0 / dt
                if self._smoothed_fps == 0.0:
                    self._smoothed_fps = instant_fps
                else:
                    self._smoothed_fps = (
                        self.fps_alpha * instant_fps
                        + (1.0 - self.fps_alpha) * self._smoothed_fps
                    )
        self._prev_frame_time = current_time
        return self._smoothed_fps

    @staticmethod
    def _draw_dashed_vline(frame: np.ndarray, x: int, y1: int, y2: int, color: tuple[int, int, int]):
        for y in range(y1, y2, 12):
            cv2.line(frame, (x, y), (x, min(y2, y + 6)), color, 1)

    def _draw_center_guide(self, frame: np.ndarray, in_deadband: bool = False):
        """Vẽ đường tâm dọc cùng 2 cặp biên vùng chết Hysteresis (enter nét liền, exit nét đứt)."""
        y_top, y_bot = 28, self.frame_height - 24
        cv2.line(frame, (self.center_x, y_top), (self.center_x, y_bot), (255, 255, 0), 1)
        cv2.line(frame, (self.center_x - 8, self.center_y), (self.center_x + 8, self.center_y), (255, 255, 0), 1)

        if self.yaw_deadband > 0:
            enter_color = (0, 230, 120) if in_deadband else (0, 200, 200)
            left_in = max(0, self.center_x - self.yaw_deadband)
            right_in = min(self.frame_width - 1, self.center_x + self.yaw_deadband)
            cv2.line(frame, (left_in, y_top), (left_in, y_bot), enter_color, 1)
            cv2.line(frame, (right_in, y_top), (right_in, y_bot), enter_color, 1)

        if self.yaw_deadband_exit > self.yaw_deadband:
            exit_color = (80, 210, 140) if in_deadband else (120, 175, 175)
            left_ex = max(0, self.center_x - self.yaw_deadband_exit)
            right_ex = min(self.frame_width - 1, self.center_x + self.yaw_deadband_exit)
            self._draw_dashed_vline(frame, left_ex, y_top, y_bot, exit_color)
            self._draw_dashed_vline(frame, right_ex, y_top, y_bot, exit_color)
            cv2.putText(
                frame,
                f"DB {self.yaw_deadband}/{self.yaw_deadband_exit}px",
                (max(4, left_ex - 6), y_bot - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                exit_color,
                1,
            )

    def _draw_targets(
        self,
        frame: np.ndarray,
        detections: list[DetectedPerson],
        stats: TelemetryStats,
    ):
        """Vẽ khung bao và nhãn ID cho từng người trong khung hình."""
        for person in detections:
            x1, y1, x2, y2 = person.bbox
            target_x, target_y = map(int, person.center)
            is_locked = stats.locked_id is not None and person.track_id == stats.locked_id

            if is_locked:
                color = (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, (target_x, target_y), 5, (0, 0, 255), -1)
                cv2.line(frame, (self.center_x, target_y), (target_x, target_y), (0, 200, 255), 2)

                label = f"[LOCKED] ID #{person.track_id}"
                if stats.current_height_px is not None and stats.ref_height_px is not None:
                    label += f" | H:{stats.current_height_px:.0f}/{stats.ref_height_px:.0f}px"

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                by1 = max(28, y1 - th - 8)
                cv2.rectangle(frame, (x1, by1), (x1 + tw + 8, by1 + th + 6), (0, 140, 0), -1)
                cv2.putText(
                    frame,
                    label,
                    (x1 + 4, by1 + th + 1),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2,
                )
            else:
                color = (0, 215, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
                label = f"ID #{person.track_id} [Click]"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(40, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    1,
                )

    def _draw_overlay(self, frame: np.ndarray, stats: TelemetryStats):
        """Vẽ thanh trạng thái trên cùng, hộp Telemetry góc trái và hướng dẫn ở đáy ảnh."""
        # 1. Thanh trạng thái trên cùng (đồng bộ 4 trạng thái IDLE / TRACK / COAST / SEARCH_HOLD)
        if stats.locked_id is None or stats.state == "IDLE":
            status_text = "STATUS: IDLE (HOVER) - Left-click a person to follow"
            status_color = (0, 215, 255)
        elif stats.state == "COAST":
            status_text = (
                f"STATUS: COAST #{stats.locked_id} "
                f"({stats.occlusion_elapsed_s:.1f}s) [{stats.ctrl_mode}]"
            )
            status_color = (0, 180, 255)
        elif stats.state == "SEARCH_HOLD" or stats.error_x_px is None:
            status_text = (
                f"STATUS: SEARCH_HOLD #{stats.locked_id} "
                f"({stats.occlusion_elapsed_s:.1f}s / {stats.lost_timeout_s:.1f}s)"
            )
            status_color = (0, 140, 255)
        else:
            status_text = f"STATUS: TRACK #{stats.locked_id} [{stats.ctrl_mode}]"
            if stats.ctrl_mode == "MPC" and stats.mpc_solve_ms > 0.0:
                status_text += f" {stats.mpc_solve_ms:.1f}ms"
            if stats.in_deadband:
                status_text += " [DB]"
            if stats.reacquire_count > 0:
                status_text += f" | R:{stats.reacquire_count}"
            status_color = (0, 255, 0)

        cv2.rectangle(frame, (0, 0), (self.frame_width, 26), (20, 20, 20), -1)
        cv2.putText(frame, status_text, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_color, 2)

        if stats.flight_mode and stats.flight_mode != "UNKNOWN":
            fc_tag = f"{stats.flight_mode} {'ARM' if stats.is_armed else 'DISARM'}"
            (fw, _), _ = cv2.getTextSize(fc_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            fc_color = (0, 255, 120) if stats.is_armed else (180, 180, 180)
            cv2.putText(frame, fc_tag, (self.frame_width - fw - 10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, fc_color, 1)

        # 2. Hộp Telemetry góc trên trái (chừa khoảng trống sạch cho vùng deadband ở tâm)
        panel_x, panel_y, panel_w, panel_h = 8, 32, 246, 122
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        locked_str = f"#{stats.locked_id}" if stats.locked_id is not None else "None"
        err_x_str = f"{stats.error_x_px:+.0f}px" if stats.error_x_px is not None else "N/A"
        err_deg_str = f"{stats.error_deg_now:+.1f}deg" if stats.error_deg_now is not None else "N/A"
        if stats.current_height_px is not None and stats.ref_height_px is not None:
            dist_str = f"{stats.current_height_px:.0f}/{stats.ref_height_px:.0f}px"
        else:
            dist_str = "N/A"
        db_tag = " [DB]" if stats.in_deadband else ""

        lines = [
            f"FPS: {stats.fps:.1f} | AI: {stats.infer_latency_ms:.1f} ms",
            f"Persons: {stats.num_targets} | Locked: {locked_str}",
            f"YawErr : {err_x_str} ({err_deg_str})",
            f"BoxH   : {dist_str}",
            f"YawRate: {stats.yaw_rate_deg_s:+.2f} deg/s{db_tag}",
            f"Vel Vx : {stats.vx_m_s:+.2f} m/s",
        ]
        for i, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (panel_x + 8, panel_y + 18 + i * 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 255, 0) if i in (0, 4, 5) else (230, 230, 230),
                1,
            )

        # 2b. Panel debug bên phải (khi bật --debug, chừa khoảng trống sạch cho vùng deadband)
        if stats.debug_lines:
            dw = 252
            dx = self.frame_width - dw - 8
            dh = 8 + 17 * len(stats.debug_lines)
            overlay = frame.copy()
            cv2.rectangle(overlay, (dx, panel_y), (dx + dw, panel_y + dh), (15, 15, 15), -1)
            cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
            for i, line in enumerate(stats.debug_lines):
                cv2.putText(frame, line, (dx + 6, panel_y + 16 + i * 17),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 255), 1)

        # 3. Thanh hướng dẫn tối giản dưới đáy
        cv2.rectangle(frame, (0, self.frame_height - 22), (self.frame_width, self.frame_height), (20, 20, 20), -1)
        cv2.putText(
            frame,
            "L-Click: Lock | R: Reset/Hover | H: HUD | D: Debug | Q: Quit",
            (10, self.frame_height - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (215, 215, 215),
            1,
        )

    def _draw_minimal(
        self,
        frame: np.ndarray,
        detections: list[DetectedPerson],
        stats: TelemetryStats,
    ):
        """Chế độ HUD tối giản: không copy/blend ảnh, chỉ vẽ tâm, bbox, dấu COAST và 1 dòng trạng thái."""
        cv2.line(frame, (self.center_x, 0), (self.center_x, self.frame_height), (255, 255, 0), 1)
        cv2.line(frame, (self.center_x - 8, self.center_y), (self.center_x + 8, self.center_y), (255, 255, 0), 1)

        for person in detections:
            x1, y1, x2, y2 = person.bbox
            is_locked = stats.locked_id is not None and person.track_id == stats.locked_id
            color = (0, 255, 0) if is_locked else (0, 215, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if is_locked else 1)
            cv2.putText(
                frame,
                f"#{person.track_id}",
                (x1, max(16, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

        if stats.state in ("COAST", "SEARCH_HOLD") and stats.predicted_x_px is not None:
            px = max(0, min(self.frame_width - 1, int(round(stats.predicted_x_px))))
            py = self.center_y
            cv2.line(frame, (px - 8, py), (px + 8, py), (0, 165, 255), 2)
            cv2.line(frame, (px, py - 8), (px, py + 8), (0, 165, 255), 2)

        if stats.locked_id is None:
            status = "IDLE"
            s_color = (0, 215, 255)
        elif stats.state == "TRACK":
            status = f"TRACK #{stats.locked_id} | Y:{stats.yaw_rate_deg_s:+.1f}"
            if stats.reacquire_count > 0:
                status += f" | R:{stats.reacquire_count}"
            s_color = (0, 255, 0)
        else:
            status = f"{stats.state} #{stats.locked_id} ({stats.occlusion_elapsed_s:.1f}s)"
            s_color = (0, 165, 255)

        if stats.ctrl_mode and stats.ctrl_mode != "PD":
            status = f"{status} [{stats.ctrl_mode}]"

        if stats.flight_mode and stats.flight_mode != "UNKNOWN":
            tag = f"{stats.flight_mode} REC" if stats.is_recording else stats.flight_mode
            status = f"[{tag}] {status}"
        elif stats.is_recording:
            status = f"[REC] {status}"

        (tw, th), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (4, 4), (14 + tw, 14 + th), (20, 20, 20), -1)
        cv2.putText(
            frame,
            status,
            (9, 9 + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            s_color,
            2,
            cv2.LINE_AA,
        )

    def draw_hud(
        self,
        frame: np.ndarray,
        detections: list[DetectedPerson],
        stats: TelemetryStats,
    ) -> np.ndarray:
        """Vẽ HUD lên frame theo `hud_mode` ('minimal' | 'full' | 'off')."""
        if self.hud_mode == "off":
            return frame
        if self.hud_mode == "minimal":
            self._draw_minimal(frame, detections, stats)
            return frame

        self._draw_center_guide(frame, in_deadband=stats.in_deadband)
        self._draw_targets(frame, detections, stats)
        if stats.state in ("COAST", "SEARCH_HOLD") and stats.predicted_x_px is not None:
            px = max(0, min(self.frame_width - 1, int(round(stats.predicted_x_px))))
            py = self.center_y
            cv2.line(frame, (px - 10, py), (px + 10, py), (0, 165, 255), 2)
            cv2.line(frame, (px, py - 10), (px, py + 10), (0, 165, 255), 2)
        self._draw_overlay(frame, stats)
        return frame

    def log_to_terminal(self, stats: TelemetryStats, now: Optional[float] = None):
        """In thông số ra Terminal theo chu kỳ (tắt hoàn toàn nếu terminal_log_interval <= 0)."""
        if self.terminal_log_interval <= 0.0:
            return
        current_time = now if now is not None else time.monotonic()
        if current_time - self._last_terminal_log_time < self.terminal_log_interval:
            return
        self._last_terminal_log_time = current_time

        locked_str = f"#{stats.locked_id}" if stats.locked_id is not None else "None"
        err_str = f"{stats.error_x_px:+6.1f}px" if stats.error_x_px is not None else "   N/A "
        if stats.current_height_px is not None and stats.ref_height_px is not None:
            dist_h_str = f"{stats.current_height_px:3.0f}/{stats.ref_height_px:3.0f}px"
        else:
            dist_h_str = "   N/A   "

        print(
            f"[TELEMETRY] FPS: {stats.fps:5.1f} | "
            f"AI: {stats.infer_latency_ms:5.1f}ms | "
            f"Locked: {locked_str:<4} | "
            f"ErrX: {err_str} | "
            f"BoxH: {dist_h_str} | "
            f"YawRate: {stats.yaw_rate_deg_s:+6.2f} deg/s | "
            f"Vx: {stats.vx_m_s:+5.2f} m/s"
        )


if __name__ == "__main__":
    print("=== Kiểm thử độc lập Module 6: visualizer.py (TrackingVisualizer) ===")
    vis = TrackingVisualizer(yaw_deadband_px=15.0)
    vis.update_fps(now=0.0)
    fps = vis.update_fps(now=0.033)
    p1 = DetectedPerson(track_id=1, bbox=(360, 120, 440, 300), conf=0.95)
    stats = TelemetryStats(
        fps=fps,
        infer_latency_ms=17.5,
        total_latency_ms=20.0,
        locked_id=1,
        num_targets=1,
        error_x_px=80.0,
        ref_height_px=140.0,
        current_height_px=180.0,
        yaw_rate_deg_s=6.4,
        vx_m_s=-0.50,
    )
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    out = vis.draw_hud(canvas, [p1], stats)
    assert out.shape == (480, 640, 3) and out.sum() > 0
    vis.log_to_terminal(stats, now=1.0)
    print("[PASS] Vẽ HUD và xuất log Terminal thành công!")
    print("=== Module visualizer.py hoạt động tốt! ===")
