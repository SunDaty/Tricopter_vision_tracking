# src/metrics.py
"""
Module đo đạc & đánh giá hệ thống (bật bằng --debug):
FPS suy luận, độ trễ capture->bbox, chất lượng bám (mất track / nghi đổi ID),
đáp ứng bước & độ vọt lố yaw, độ trễ toàn hệ thống (ảnh -> lệnh -> đáp ứng drone).
Mọi mốc thời gian phía Pi dùng time.monotonic() (giây).
"""
from collections import deque
import csv
import math
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np


class RollingStats:
    """Lưu mẫu và tính mean / P50 / P95 / max. `window` dùng cho số liệu live."""

    def __init__(self, window: int = 300, max_keep: int = 200000):
        self._all: list[float] = []
        self._win: deque[float] = deque(maxlen=window)
        self._max_keep = max_keep

    def add(self, v: float):
        if len(self._all) < self._max_keep:
            self._all.append(float(v))
        self._win.append(float(v))

    @staticmethod
    def _summ(data) -> dict:
        if len(data) == 0:
            return {"n": 0, "mean": float("nan"), "p50": float("nan"),
                    "p95": float("nan"), "max": float("nan")}
        a = np.asarray(data, dtype=float)
        return {"n": len(a), "mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
                "p95": float(np.percentile(a, 95)), "max": float(a.max())}

    def live(self) -> dict:
        return self._summ(self._win)

    def total(self) -> dict:
        return self._summ(self._all)


class ClockSync:
    """
    Ước lượng offset đồng hồ Pixhawk/SITL -> Pi bằng MAVLink TIMESYNC (lọc theo RTT nhỏ nhất).
    Hỗ trợ phát hiện trôi tốc độ đồng hồ (ví dụ Gazebo RTF < 1.0) và loại bỏ mẫu quá hạn `max_age_s`.
    """

    def __init__(self, keep: int = 10, max_age_s: float = 3.0, drift_reset_ms: float = 50.0):
        self.max_age_s = max(0.5, float(max_age_s))
        self.drift_reset_ns = max(5.0, float(drift_reset_ms)) * 1e6
        self._samples: deque[tuple[float, float, float]] = deque(maxlen=keep)  # (t_wall_s, rtt_ns, offset_ns)
        self._lock = threading.Lock()

    def update(self, ts1_ns: int, tc1_ns: int, now_ns: int):
        rtt = now_ns - ts1_ns
        if rtt <= 0:
            return
        t_wall = now_ns / 1e9
        new_offset = float(tc1_ns - (ts1_ns + rtt / 2.0))
        with self._lock:
            if self._samples:
                # Nếu offset mới lệch mạnh so với mẫu đang dùng (Gazebo RTF != 1 hoặc FC reboot) -> xả mẫu cũ
                best_old_offset = min(self._samples, key=lambda s: s[1])[2]
                if abs(new_offset - best_old_offset) > self.drift_reset_ns:
                    self._samples.clear()
            self._samples.append((t_wall, float(rtt), new_offset))
            cutoff = t_wall - self.max_age_s
            while len(self._samples) > 1 and self._samples[0][0] < cutoff:
                self._samples.popleft()

    @property
    def ready(self) -> bool:
        with self._lock:
            return len(self._samples) > 0

    @property
    def rtt_ms(self) -> Optional[float]:
        with self._lock:
            return min(s[1] for s in self._samples) / 1e6 if self._samples else None

    def to_pi_time(self, fc_time_ns: float, now: Optional[float] = None) -> Optional[float]:
        """Đổi thời gian Pixhawk/SITL (ns) sang đồng hồ monotonic của máy chạy (giây)."""
        with self._lock:
            if not self._samples:
                return None
            if now is not None:
                fresh = [s for s in self._samples if (now - s[0]) <= self.max_age_s]
                pool = fresh if fresh else [self._samples[-1]]
            else:
                pool = list(self._samples)
            offset = min(pool, key=lambda s: s[1])[2]
            return (fc_time_ns - offset) / 1e9


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class IdQualityMonitor:
    """Đếm mất track ID khóa và nghi ngờ đổi ID (ID mới, IoU>=0.3 với bbox cuối, trong N khung)."""

    def __init__(self, window_frames: int = 10, iou_thresh: float = 0.3):
        self.window_frames = window_frames
        self.iou_thresh = iou_thresh
        self.lock_loss = 0
        self.suspected_switches = 0
        self.reacquire_count = 0
        self.known_ids: set[int] = set()
        self._cur_lock: Optional[int] = None
        self._last_bbox = None
        self._missing = 0
        self._known_at_loss: set[int] = set()
        self._switch_flagged = False

    def reset_gap(self):
        """Xả trạng thái theo dõi tạm thời khi tạm dừng ghi (rời GUIDED), giữ tổng đếm tích lũy."""
        self._cur_lock = None
        self._last_bbox = None
        self._missing = 0
        self._known_at_loss = set()
        self._switch_flagged = False

    def update(self, detections, locked_id: Optional[int], reacq_flag: bool = False) -> bool:
        """Trả True nếu khung này bị đánh dấu nghi đổi ID."""
        flag = False
        ids = {d.track_id for d in detections}
        if reacq_flag and locked_id is not None:
            self.reacquire_count += 1
            self._cur_lock = locked_id
            self._missing = 0
            self._switch_flagged = False
        elif locked_id != self._cur_lock:  # chọn mục tiêu mới / hủy khóa
            self._cur_lock = locked_id
            self._last_bbox, self._missing, self._switch_flagged = None, 0, False
        if locked_id is not None:
            target = next((d for d in detections if d.track_id == locked_id), None)
            if target is not None:
                self._last_bbox, self._missing, self._switch_flagged = target.bbox, 0, False
            elif self._last_bbox is not None:
                if self._missing == 0:
                    self.lock_loss += 1
                    self._known_at_loss = set(self.known_ids)
                self._missing += 1
                if self._missing <= self.window_frames and not self._switch_flagged:
                    for d in detections:
                        if d.track_id not in self._known_at_loss and \
                                _iou(d.bbox, self._last_bbox) >= self.iou_thresh:
                            self.suspected_switches += 1
                            self._switch_flagged = flag = True
                            break
        self.known_ids |= ids
        return flag


class YawStepAnalyzer:
    """Phát hiện 'bước' sai số ngang (|e| vượt ngưỡng) rồi đo rise / settling / overshoot."""

    def __init__(self, deadband_px: float, start_px: float = 60.0, timeout_s: float = 10.0,
                 settle_hold_s: float = 0.5, hfov_deg: float = 66.0, frame_width: int = 640,
                 settle_px: Optional[float] = None, max_gap_s: float = 0.35):
        self.deadband = float(deadband_px)
        # Đồng bộ ngưỡng xác lập với HysteresisDeadband (exit_px) nếu được truyền
        self.settle_band = max(self.deadband, float(settle_px) if settle_px is not None else self.deadband)
        self.start_px = start_px
        self.timeout_s = timeout_s
        self.settle_hold_s = settle_hold_s
        self.max_gap_s = max(0.0, float(max_gap_s))
        self.focal_px = (frame_width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        self.steps: list[dict] = []
        self._active: Optional[dict] = None
        self._prev_small = True

    def reset_active(self):
        """Hủy bước nhảy đang dở dang khi tạm dừng ghi (rời GUIDED)."""
        self._active = None
        self._prev_small = True

    def update(self, t: float, err_x: Optional[float], yaw_deg: Optional[float]):
        if err_x is None:
            if self._active is not None:
                last_t = self._active["s"][-1][0]
                if (t - last_t) <= self.max_gap_s:
                    # Bỏ qua rớt phát hiện chớp nhoáng (1-3 khung COAST) để không cắt đứt bước nhảy
                    return
                self._active = None
            self._prev_small = True
            return
        a = self._active
        if a is None:
            if abs(err_x) >= self.start_px and self._prev_small:
                self._active = {"t0": t, "e0": err_x, "s": [(t, err_x, yaw_deg)], "in_db_since": None}
            self._prev_small = abs(err_x) < self.start_px
            return
        a["s"].append((t, err_x, yaw_deg))
        if abs(err_x) <= self.settle_band:
            a["in_db_since"] = a["in_db_since"] if a["in_db_since"] is not None else t
        else:
            a["in_db_since"] = None
        settled = a["in_db_since"] is not None and t - a["in_db_since"] >= self.settle_hold_s
        if settled or t - a["t0"] >= self.timeout_s:
            self._finish(settled)
            self._active = None
            self._prev_small = abs(err_x) < self.start_px

    def _finish(self, settled: bool):
        a = self._active
        s, e0, t0 = a["s"], a["e0"], a["t0"]
        sign = 1.0 if e0 > 0 else -1.0
        thr = max(0.1 * abs(e0), self.settle_band)
        rise = next((t - t0 for t, e, _ in s if abs(e) <= thr), float("nan"))
        settle = (a["in_db_since"] - t0) if settled else float("nan")
        over_px = max(0.0, max(-sign * e for _, e, _ in s))
        yaws = [y for _, _, y in s if y is not None]
        yaw_step = yaw_over = float("nan")
        if len(yaws) >= 2:
            u = np.degrees(np.unwrap(np.radians(yaws)))
            travel = u[-1] - u[0]
            d = 1.0 if travel >= 0 else -1.0
            yaw_step = float(abs(travel))
            yaw_over = float(max(0.0, max(d * (u - u[-1]))))
        self.steps.append({
            "t0": t0, "e0_px": e0, "e0_deg": math.degrees(math.atan(e0 / self.focal_px)),
            "rise_s": rise, "settle_s": settle, "overshoot_pct": over_px / abs(e0) * 100.0,
            "yaw_travel_deg": yaw_step, "yaw_overshoot_deg": yaw_over, "settled": settled,
        })


class CmdResponseTracker:
    """
    Đo cmd->đáp ứng drone (yawspeed) và e2e (capture->đáp ứng) khi lệnh yaw rời vùng tĩnh.
    Hỗ trợ cả lệnh nhảy bậc thang trực tiếp lẫn lệnh tăng mượt qua SlewRateLimiter ở 15–30 FPS.
    """

    def __init__(self, jump_deg_s: float = 5.0, quiet_deg_s: float = 1.0,
                 timeout_s: float = 2.0, ramp_window_s: float = 0.5):
        self.jump, self.quiet, self.timeout = jump_deg_s, quiet_deg_s, timeout_s
        self.ramp_window_s = ramp_window_s
        self._armed_from_quiet = False
        self._rise_t_cmd: Optional[float] = None
        self._rise_t_cap: Optional[float] = None
        self._rise_sign: float = 0.0
        self._pending: Optional[dict] = None
        self.cmd_to_resp = RollingStats()
        self.e2e = RollingStats()
        self.misses = 0

    def reset_pending(self):
        """Xả pha đo E2E đang dở dang khi tạm dừng ghi để không tính misses oan."""
        self._armed_from_quiet = False
        self._rise_t_cmd = None
        self._rise_t_cap = None
        self._rise_sign = 0.0
        self._pending = None

    def on_command(self, t_cmd: float, t_capture: float, yaw_cmd: float):
        if self._pending is not None and t_cmd - self._pending["t_cmd"] > self.timeout:
            self.misses += 1
            self._pending = None

        abs_cmd = abs(yaw_cmd)
        if abs_cmd < self.quiet:
            self._armed_from_quiet = True
            self._rise_t_cmd = None
            self._rise_t_cap = None
            self._rise_sign = 0.0
            return

        if self._pending is None and self._armed_from_quiet:
            sign = 1.0 if yaw_cmd > 0.0 else -1.0
            if self._rise_t_cmd is None:
                self._rise_t_cmd = t_cmd
                self._rise_t_cap = t_capture
                self._rise_sign = sign
            elif sign != self._rise_sign or (t_cmd - self._rise_t_cmd) > self.ramp_window_s:
                # Lệnh đảo chiều hoặc tăng quá chậm trước khi đạt ngưỡng -> hủy pha ramp này
                self._armed_from_quiet = False
                self._rise_t_cmd = None
                self._rise_t_cap = None
                return

            if abs_cmd >= self.jump:
                self._pending = {
                    "t_cmd": self._rise_t_cmd,
                    "t_cap": self._rise_t_cap,
                    "cmd": yaw_cmd,
                }
                self._armed_from_quiet = False
                self._rise_t_cmd = None
                self._rise_t_cap = None

    def on_attitude(self, t_pi: float, yawspeed_deg_s: float):
        p = self._pending
        if p is None or t_pi < p["t_cmd"]:
            return
        if yawspeed_deg_s * p["cmd"] > 0 and abs(yawspeed_deg_s) >= max(2.0, 0.2 * abs(p["cmd"])):
            self.cmd_to_resp.add((t_pi - p["t_cmd"]) * 1000.0)
            self.e2e.add((t_pi - p["t_cap"]) * 1000.0)
            self._pending = None


CSV_FIELDS = [
    "frame", "t_capture", "infer_ms", "cap2bbox_ms", "cap2cmd_ms", "locked_id", "n_det",
    "err_x", "yaw_cmd", "vx_cmd", "yaw_att_deg", "yawspeed_att", "id_switch_flag",
    "state", "err_deg_now", "psi_cap_deg", "reacq_flag",
    "cur_h_px", "ref_h_px", "pitch_att_deg", "ctrl_mode", "mpc_ms", "flight_mode",
]
STEP_FIELDS = ["t0", "e0_px", "e0_deg", "rise_s", "settle_s", "overshoot_pct",
               "yaw_travel_deg", "yaw_overshoot_deg", "settled"]


class DebugMetrics:
    def __init__(self, out_dir: str, deadband_px: float, hfov_deg: float = 66.0,
                 frame_width: int = 640, settle_px: Optional[float] = None,
                 clock_sync: Optional[ClockSync] = None, guided_only: bool = False):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.clock_sync = clock_sync if clock_sync is not None else ClockSync()
        self.guided_only = bool(guided_only)
        self.infer_ms = RollingStats()
        self.cap2bbox = RollingStats()
        self.cap2cmd = RollingStats()
        self.id_mon = IdQualityMonitor()
        self.yaw = YawStepAnalyzer(
            deadband_px, hfov_deg=hfov_deg, frame_width=frame_width, settle_px=settle_px
        )
        self.resp = CmdResponseTracker()
        self._done_times: deque[float] = deque(maxlen=120)
        self._frames = 0
        self._t_start = time.monotonic()
        self._recording: bool = not self.guided_only
        self._active_dur_s: float = 0.0
        self._rec_segment_start: Optional[float] = self._t_start if self._recording else None
        self._last_yaw: Optional[float] = None
        self._last_yawspeed: Optional[float] = None
        self._att_rx_count: int = 0
        self._locked_frames: int = 0
        self._locked_nodet_frames: int = 0
        self._state_counts: dict[str, int] = {"IDLE": 0, "TRACK": 0, "COAST": 0, "SEARCH_HOLD": 0}
        self._csv_f = open(self.out_dir / "frames.csv", "w", newline="")
        self._csv = csv.DictWriter(self._csv_f, fieldnames=CSV_FIELDS)
        self._csv.writeheader()

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def set_recording(self, active: bool, now: Optional[float] = None) -> bool:
        """Bật/tắt ghi dữ liệu (chế độ guided_only). Trả True nếu trạng thái ghi vừa thay đổi."""
        cur = time.monotonic() if now is None else float(now)
        want = True if not self.guided_only else bool(active)
        with self._lock:
            if want == self._recording:
                return False
            if want:
                self._recording = True
                self._rec_segment_start = cur
            else:
                if self._rec_segment_start is not None:
                    self._active_dur_s += max(0.0, cur - self._rec_segment_start)
                    self._rec_segment_start = None
                self._recording = False
                self.yaw.reset_active()
                self.resp.reset_pending()
                self.id_mon.reset_gap()
                self._done_times.clear()
            return True

    def _active_duration_locked(self, now: Optional[float] = None) -> float:
        dur = self._active_dur_s
        if self._recording and self._rec_segment_start is not None:
            cur = time.monotonic() if now is None else float(now)
            dur += max(0.0, cur - self._rec_segment_start)
        return dur

    # --- Gọi từ luồng MAVLink: fc_time_ms = ATTITUDE.time_boot_ms (hoặc None) ---
    def on_attitude(self, t_arrival: float, yaw_deg: float, yawspeed_deg_s: float,
                    fc_time_ms: Optional[float] = None):
        t_pi = t_arrival
        if fc_time_ms is not None:
            conv = self.clock_sync.to_pi_time(fc_time_ms * 1e6, now=t_arrival)
            if conv is not None and abs(conv - t_arrival) < 1.0:  # chặn offset lỗi
                t_pi = conv
        with self._lock:
            self._last_yaw, self._last_yawspeed = yaw_deg, yawspeed_deg_s
            if not self._recording:
                return
            self._att_rx_count += 1
            self.resp.on_attitude(t_pi, yawspeed_deg_s)

    def on_frame(self, frame_idx, t_capture, t_infer_start, t_infer_end, t_cmd_sent,
                 detections, locked_id, err_x, yaw_cmd, vx_cmd,
                 state: str = "", err_deg_now: Optional[float] = None,
                 psi_cap_deg: Optional[float] = None, reacq_flag: bool = False,
                 cur_h_px: Optional[float] = None, ref_h_px: Optional[float] = None,
                 pitch_att_deg: Optional[float] = None,
                 ctrl_mode: str = "PD", mpc_ms: float = 0.0, flight_mode: str = ""):
        with self._lock:
            if not self._recording:
                return
            self._frames += 1
            if state in self._state_counts:
                self._state_counts[state] += 1
            if state in ("TRACK", "COAST", "SEARCH_HOLD"):
                self._locked_frames += 1
                if len(detections) == 0:
                    self._locked_nodet_frames += 1
            infer = (t_infer_end - t_infer_start) * 1000.0
            c2b = (t_infer_end - t_capture) * 1000.0
            c2c = (t_cmd_sent - t_capture) * 1000.0
            if frame_idx > 0 or self._frames > 1:  # bỏ khung đầu (warm-up YOLO) khỏi thống kê độ trễ
                self.infer_ms.add(infer)
                self.cap2bbox.add(c2b)
                self.cap2cmd.add(c2c)
            self._done_times.append(t_infer_end)
            flag = self.id_mon.update(detections, locked_id, reacq_flag=reacq_flag)
            self.yaw.update(t_infer_end, err_x, self._last_yaw)
            self.resp.on_command(t_cmd_sent, t_capture, yaw_cmd)
            self._csv.writerow({
                "frame": frame_idx, "t_capture": f"{t_capture:.4f}", "infer_ms": f"{infer:.2f}",
                "cap2bbox_ms": f"{c2b:.2f}", "cap2cmd_ms": f"{c2c:.2f}",
                "locked_id": "" if locked_id is None else locked_id, "n_det": len(detections),
                "err_x": "" if err_x is None else f"{err_x:.1f}", "yaw_cmd": f"{yaw_cmd:.2f}",
                "vx_cmd": f"{vx_cmd:.2f}",
                "yaw_att_deg": "" if self._last_yaw is None else f"{self._last_yaw:.2f}",
                "yawspeed_att": "" if self._last_yawspeed is None else f"{self._last_yawspeed:.2f}",
                "id_switch_flag": int(flag),
                "state": state,
                "err_deg_now": "" if err_deg_now is None else f"{err_deg_now:.2f}",
                "psi_cap_deg": "" if psi_cap_deg is None else f"{psi_cap_deg:.2f}",
                "reacq_flag": int(reacq_flag),
                "cur_h_px": "" if cur_h_px is None else f"{cur_h_px:.1f}",
                "ref_h_px": "" if ref_h_px is None else f"{ref_h_px:.1f}",
                "pitch_att_deg": "" if pitch_att_deg is None else f"{pitch_att_deg:.2f}",
                "ctrl_mode": ctrl_mode,
                "mpc_ms": f"{mpc_ms:.2f}",
                "flight_mode": flight_mode,
            })

    def fps_window(self) -> float:
        d = self._done_times
        if len(d) < 2 or d[-1] - d[0] <= 0:
            return 0.0
        return (len(d) - 1) / (d[-1] - d[0])

    def hud_lines(self) -> list[str]:
        with self._lock:
            inf, c2b = self.infer_ms.live(), self.cap2bbox.live()
            e2e = self.resp.e2e.live()
            last = self.yaw.steps[-1] if self.yaw.steps else None
            infer_fps = 1000.0 / inf["mean"] if inf["n"] and inf["mean"] > 0 else 0.0
            lines = [
                f"InferFPS: {infer_fps:.1f} | Loop: {self.fps_window():.1f}",
                f"Cap>bbox ms: {c2b['mean']:.0f} avg / {c2b['p95']:.0f} p95",
                f"ID loss: {self.id_mon.lock_loss} | ID sw?: {self.id_mon.suspected_switches}",
            ]
            if last is not None:
                lines.append(f"Yaw rise {last['rise_s']:.2f}s | OS {last['overshoot_pct']:.0f}%")
            else:
                lines.append("Yaw step: waiting")
            lines.append(f"E2E ms: {e2e['mean']:.0f} avg / {e2e['p95']:.0f} p95 (n={e2e['n']})")
            return lines

    def _state_summary_line(self) -> str:
        active = self._state_counts["TRACK"] + self._state_counts["COAST"] + self._state_counts["SEARCH_HOLD"]
        if active <= 0:
            return "Trạng thái bám: chưa khóa mục tiêu"
        tr = self._state_counts["TRACK"] / active * 100.0
        co = self._state_counts["COAST"] / active * 100.0
        sh = self._state_counts["SEARCH_HOLD"] / active * 100.0
        miss_pct = (self._locked_nodet_frames / self._locked_frames * 100.0) if self._locked_frames > 0 else 0.0
        return (
            f"Trạng thái khi khóa ({active} khung): TRACK {tr:.1f}% | COAST {co:.1f}% | HOLD {sh:.1f}%\n"
            f"Tỷ lệ mất người khi khóa (n_det=0): {self._locked_nodet_frames}/{self._locked_frames} khung "
            f"({miss_pct:.1f}%) | Mất bám (COAST+HOLD): {co + sh:.1f}%"
        )

    def report(self) -> str:
        with self._lock:
            def row(name, s):
                return (f"{name:<28} n={s['n']:<6} mean={s['mean']:7.1f}  p50={s['p50']:7.1f}  "
                        f"p95={s['p95']:7.1f}  max={s['max']:7.1f}")
            inf = self.infer_ms.total()
            raw_dur = self._active_duration_locked()
            dur = max(1e-6, raw_dur)
            fps_avg = (self._frames / dur) if raw_dur > 0.0 else 0.0
            att_hz = (self._att_rx_count / dur) if raw_dur > 0.0 else 0.0
            dur_label = "Thời lượng (GUIDED)" if self.guided_only else "Thời lượng"
            mode_note = " | Chế độ ghi: CHỈ KHI GUIDED" if self.guided_only else ""
            steps = self.yaw.steps
            L = ["=== BÁO CÁO DEBUG HỆ THỐNG ===",
                 f"{dur_label}: {raw_dur:.1f}s | Số khung: {self._frames} | "
                 f"Pipeline FPS TB: {fps_avg:.1f} | "
                 f"Infer FPS (1/mean): {1000.0 / inf['mean'] if inf['n'] else 0:.1f}{mode_note}",
                 row("Infer (ms)", inf),
                 row("Capture->bbox (ms)", self.cap2bbox.total()),
                 row("Capture->cmd sent (ms)", self.cap2cmd.total()),
                 row("Cmd->drone response (ms)", self.resp.cmd_to_resp.total()),
                 row("E2E capture->response (ms)", self.resp.e2e.total()),
                 f"Phản hồi lệnh không bắt được (timeout): {self.resp.misses}",
                 f"Mất track ID khóa: {self.id_mon.lock_loss} | Nghi đổi ID: "
                 f"{self.id_mon.suspected_switches} | Tự bắt lại (RE-ACQ): "
                 f"{self.id_mon.reacquire_count} | ID duy nhất: {len(self.id_mon.known_ids)}",
                 self._state_summary_line(),
                 f"Đồng bộ đồng hồ: " + (f"OK, RTT min {self.clock_sync.rtt_ms:.2f} ms"
                                         if self.clock_sync.ready else "KHÔNG (dùng thời điểm nhận gói)")
                 + f" | Tần số nhận ATTITUDE TB: {att_hz:.1f} Hz ({self._att_rx_count} gói)",
                 f"Số bước yaw đo được: {len(steps)}"]
            if self.guided_only and self._frames == 0:
                L.append("Chú ý: Phiên chạy chưa vào chế độ GUIDED nên chưa ghi nhận mẫu đo nào.")
            if steps:
                def m(k):
                    v = [s[k] for s in steps if not math.isnan(s[k])]
                    return float(np.mean(v)) if v else float("nan")
                L.append(f"  Rise TB {m('rise_s'):.2f}s | Settling TB {m('settle_s'):.2f}s | "
                         f"Overshoot TB {m('overshoot_pct'):.1f}% (max "
                         f"{max(s['overshoot_pct'] for s in steps):.1f}%) | "
                         f"Yaw overshoot TB {m('yaw_overshoot_deg'):.1f}°")
            return "\n".join(L)

    def close(self) -> str:
        text = self.report()
        with self._lock:
            self._csv_f.close()
            with open(self.out_dir / "steps.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=STEP_FIELDS)
                w.writeheader()
                for s in self.yaw.steps:
                    w.writerow({k: s[k] for k in STEP_FIELDS})
        (self.out_dir / "report.txt").write_text(text, encoding="utf-8")
        return text


if __name__ == "__main__":
    import tempfile
    from detector import DetectedPerson

    print("=== Kiểm thử độc lập: metrics.py ===")
    rs = RollingStats()
    for v in range(1, 101):
        rs.add(v)
    t = rs.total()
    assert abs(t["mean"] - 50.5) < 1e-6 and abs(t["p95"] - 95.05) < 1e-6
    print("[PASS] RollingStats mean/P95")

    cs = ClockSync()
    cs.update(ts1_ns=1_000_000_000, tc1_ns=6_000_000_000 + 1_000_000, now_ns=1_002_000_000)
    assert abs(cs.to_pi_time(6_000_000_000) - 1.0) < 1e-6 - 0 or abs(cs.to_pi_time(6e9) - 1.0) < 1e-3
    print("[PASS] ClockSync offset")

    mon = IdQualityMonitor()
    a = DetectedPerson(1, (100, 100, 200, 300), 0.9)
    mon.update([a], 1)
    mon.update([], 1)
    sw = mon.update([DetectedPerson(7, (105, 100, 205, 300), 0.9)], 1)
    assert mon.lock_loss == 1 and mon.suspected_switches == 1 and sw
    print("[PASS] IdQualityMonitor (mất track + nghi đổi ID)")

    # Đáp ứng bước tổng hợp: e0=200 -> vọt qua 0 tới -40 -> về 0
    ya = YawStepAnalyzer(deadband_px=15.0)
    ts = np.arange(0, 4.0, 0.05)
    for tt in ts:
        e = 200 * math.exp(-1.5 * tt) * math.cos(4 * tt)
        ya.update(float(tt), float(e), None)
    for tt in np.arange(4.0, 5.0, 0.05):
        ya.update(float(tt), 0.0, None)
    assert ya.steps, "Không phát hiện bước"
    s0 = ya.steps[0]
    assert s0["overshoot_pct"] > 5.0 and s0["settled"]
    print(f"[PASS] YawStepAnalyzer: rise={s0['rise_s']:.2f}s settle={s0['settle_s']:.2f}s "
          f"OS={s0['overshoot_pct']:.1f}%")

    cr = CmdResponseTracker()
    cr.on_command(t_cmd=10.0, t_capture=9.95, yaw_cmd=0.0)
    cr.on_command(t_cmd=10.1, t_capture=10.05, yaw_cmd=10.0)
    cr.on_attitude(10.15, 0.5)
    cr.on_attitude(10.2, 4.0)
    assert abs(cr.cmd_to_resp.total()["mean"] - 100.0) < 1e-6
    assert abs(cr.e2e.total()["mean"] - 150.0) < 1e-6
    print("[PASS] CmdResponseTracker (cmd->resp 100ms, e2e 150ms)")

    with tempfile.TemporaryDirectory() as d:
        dm = DebugMetrics(d, deadband_px=15.0)
        for i in range(5):
            tc = time.monotonic()
            dm.on_frame(i, tc, tc + 0.01, tc + 0.03, tc + 0.031, [a], 1, 20.0, 1.0, 0.0)
        assert "BÁO CÁO" in dm.close() and (Path(d) / "frames.csv").exists()
    print("[PASS] DebugMetrics CSV + report")
    print("=== Module metrics.py hoạt động tốt! ===")
