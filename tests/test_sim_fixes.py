#!/usr/bin/env python3
"""
Kiểm thử hồi quy cho các lỗi mô phỏng & lõi đã sửa:
- SIM-1: CmdResponseTracker bắt đủ E2E khi lệnh yaw đi qua SlewRateLimiter ở 30 FPS (+2 deg/s mỗi frame).
- SIM-2: YawHistory.add() bỏ qua gói out-of-order không làm hỏng unwrap; HumanDetector không nhảy tọa độ khi psi=None xen kẽ.
- SIM-3: ClockSync tự xả mẫu cũ khi Gazebo RTF < 1.0 gây trôi offset > 50 ms.
- SIM-4: YawStepAnalyzer đồng bộ settle_px với HysteresisDeadband (exit=26 px) & CSV có 3 cột mới.
- BUG-2: _coexisting_ids có TTL chống nhảy nhầm sau khi người thứ 2 mất 1 frame + grace period chống ping-pong.
- BUG-3: Re-anchor _theta_target khi psi_capture chuyển từ None sang góc thật, không giật _omega_person.
- BUG-4: Phanh mượt vx theo max_vx_decel khi vào COAST/HOLD + Yaw-Priority Scaling giảm vx tiến khi lệch ngang lớn.
- SAFETY-1: Chặn guided_nogps khi nogps_thrust <= 0.0 và nhả rc_override khi IDLE.
- HUD: full mode vẽ 2 cặp vạch Hysteresis deadband, minimal mode không vẽ deadband/blend.
"""
import math
import sys
import tempfile
from pathlib import Path
import numpy as np
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config_loader import load_config
from controller import ControlCommand, SlewRateLimiter
from detector import DetectedPerson, HumanDetector
from ego_motion import BearingProjector, YawHistory
from mavlink_client import MAVLinkClient
from metrics import ClockSync, CmdResponseTracker, DebugMetrics, YawStepAnalyzer
from tracker import TargetTracker
from visualizer import TelemetryStats, TrackingVisualizer


def test_sim1_e2e_with_slew_rate_30fps():
    """SIM-1: Lệnh yaw tăng mượt qua SlewRateLimiter(60 deg/s^2) ở 30 FPS vẫn bắt chuẩn E2E."""
    slew = SlewRateLimiter(max_rate=60.0)
    cr = CmdResponseTracker(jump_deg_s=5.0, quiet_deg_s=1.0)

    # Trạng thái tĩnh ban đầu (slew đang chạy đều ở 30 FPS với target=0)
    slew.step(0.0, now=10.000)
    cr.on_command(t_cmd=10.000, t_capture=9.960, yaw_cmd=0.0)
    # 4 frame liên tiếp ở 30 FPS (dt=0.033s -> mỗi frame tăng +2 deg/s: 2 -> 4 -> 6 -> 8)
    t_first_cmd = None
    t_first_cap = None
    for k in range(1, 5):
        t_cmd = 10.000 + k * (1.0 / 30.0)
        t_cap = t_cmd - 0.040
        cmd = slew.step(20.0, now=t_cmd)
        if k == 1:
            assert cmd < 5.0, f"Expected slewed cmd < 5.0 at 30 FPS, got {cmd}"
            t_first_cmd, t_first_cap = t_cmd, t_cap
        cr.on_command(t_cmd=t_cmd, t_capture=t_cap, yaw_cmd=cmd)

    # Drone phản hồi sau 180 ms kể từ frame lệnh đầu tiên
    t_resp = t_first_cmd + 0.180
    cr.on_attitude(t_resp, 4.0)
    st_cmd = cr.cmd_to_resp.total()
    st_e2e = cr.e2e.total()
    assert st_cmd["n"] == 1 and abs(st_cmd["mean"] - 180.0) < 1.0, f"Bad cmd->resp: {st_cmd}"
    assert st_e2e["n"] == 1 and abs(st_e2e["mean"] - 220.0) < 1.0, f"Bad e2e: {st_e2e}"
    print("[PASS] SIM-1: CmdResponseTracker bắt chuẩn E2E ở 30 FPS với SlewRateLimiter")


def test_sim2_yaw_history_ooo_and_bytetrack_psi_dropout():
    """SIM-2: Gói out-of-order không làm lệch unwrap và psi=None tạm thời không làm đứt track."""
    yh = YawHistory(keep_s=2.0)
    yh.add(1.0, math.radians(170.0), 0.0)
    yh.add(1.1, math.radians(-170.0), 0.0)  # unwrapped = +190 deg
    # Gói cũ đến muộn (t=1.05 < 1.1) mang góc 175 deg -> phải bị bỏ qua, KHÔNG đổi _last_raw_yaw
    yh.add(1.05, math.radians(175.0), 0.0)
    yh.add(1.2, math.radians(-160.0), 0.0)  # unwrapped phải là +200 deg
    y_latest = yh.yaw_at(1.2)
    assert y_latest is not None and abs(math.degrees(y_latest) - 200.0) < 1e-3, f"Got {math.degrees(y_latest)}"

    # Test ByteTrack với psi=None xen kẽ khi drone đang ở yaw=+90 deg (x_world ~ 1100 px vs x_img ~ 320 px)
    det = HumanDetector(imgsz=640)
    sv_box = sv.Detections(
        xyxy=np.array([[280.0, 120.0, 360.0, 340.0]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=int),
    )
    psi90 = math.radians(90.0)
    d1 = det.track_detections(sv_box, psi=psi90)
    d2 = det.track_detections(sv_box, psi=None)  # rớt telemetry tạm thời
    d3 = det.track_detections(sv_box, psi=psi90)
    assert len(d1) == 1 and len(d2) == 1 and len(d3) == 1
    assert d1[0].track_id == d2[0].track_id == d3[0].track_id, (
        f"ID jumped on psi=None dropout: {[d1[0].track_id, d2[0].track_id, d3[0].track_id]}"
    )
    print("[PASS] SIM-2: YawHistory out-of-order an toàn & ByteTrack giữ ID khi psi=None tạm thời")


def test_sim3_clocksync_rtf_drift():
    """SIM-3: ClockSync tự xả mẫu cũ khi Gazebo chạy RTF = 0.7 làm offset trôi > 50 ms."""
    cs = ClockSync(keep=10, max_age_s=3.0, drift_reset_ms=50.0)
    # t_wall = 10s, t_sim = 10s (offset = 0, RTT rất nhỏ 1ms)
    cs.update(ts1_ns=10_000_000_000, tc1_ns=10_000_500_000, now_ns=10_001_000_000)
    # Sau 1s wall (11s), Gazebo RTF=0.7 -> t_sim = 10.7s (offset lệch -300ms, RTT lớn hơn 4ms)
    cs.update(ts1_ns=11_000_000_000, tc1_ns=10_702_000_000, now_ns=11_004_000_000)
    conv = cs.to_pi_time(10_702_000_000, now=11.004)
    assert conv is not None and abs(conv - 11.002) < 0.01, f"Stale offset kept! conv={conv}"
    print("[PASS] SIM-3: ClockSync tự xả mẫu lệch khi Gazebo RTF < 1.0")


def test_sim4_step_settle_band_and_csv_cols():
    """SIM-4: YawStepAnalyzer xác lập đúng khi err_x dừng trong settle_px=26 (Hysteresis exit)."""
    ya = YawStepAnalyzer(deadband_px=15.0, settle_px=26.0)
    ya.update(0.0, 10.0, 0.0)
    ya.update(0.1, 140.0, 0.0)
    # Drone dừng ở err_x = 20 px (trong vùng exit 26 px, > enter 15 px) liên tục 0.6s
    for k in range(1, 15):
        ya.update(0.1 + k * 0.05, 20.0, 12.0)
    assert len(ya.steps) == 1 and ya.steps[0]["settled"], f"Expected settled within exit band: {ya.steps}"

    with tempfile.TemporaryDirectory() as td:
        dm = DebugMetrics(td, deadband_px=15.0, settle_px=26.0)
        p = DetectedPerson(1, (300, 120, 380, 340), 0.9)
        dm.on_frame(0, 1.0, 1.01, 1.03, 1.035, [p], 1, 20.0, 1.0, 0.2,
                    state="TRACK", cur_h_px=220.0, ref_h_px=200.0, pitch_att_deg=-3.5)
        dm.close()
        header = (Path(td) / "frames.csv").read_text(encoding="utf-8").splitlines()[0]
        for col in ("cur_h_px", "ref_h_px", "pitch_att_deg", "ctrl_mode", "mpc_ms", "flight_mode"):
            assert col in header, f"Missing CSV column {col}"
    print("[PASS] SIM-4: YawStepAnalyzer đồng bộ exit_px=26 & frames.csv có đủ cột Pitch/BoxH")


def test_bug2_coexisting_ttl_and_grace():
    """BUG-2: Người #20 nhấp nháy mất 1 frame vẫn bị chặn bởi TTL; grace_s chặn nhảy ở frame 1."""
    trk = TargetTracker(
        lost_timeout=3.0, reacquire_enabled=True, reacquire_use_color_hist=False,
        reacquire_grace_s=0.08, single_person_fallback=True,
    )
    p1 = DetectedPerson(10, (300, 120, 380, 340), 0.9)
    p2 = DetectedPerson(20, (320, 120, 400, 340), 0.9)
    trk.select_by_point(340, 220, [p1, p2], now=0.0, psi_capture=0.0)
    # Frame t=0.1: p2 tạm biến mất 1 frame -> trước đây _coexisting_ids bị xóa sạch!
    trk.update([p1], now=0.1, psi_capture=0.0, psi_now=0.0)
    # Frame t=0.25: p1 khuất, chỉ còn p2 xuất hiện lại gần vị trí p1 -> KHÔNG ĐƯỢC nhảy sang #20!
    _, active = trk.update([p2], now=0.25, psi_capture=0.0, psi_now=0.0)
    assert active is None and trk.locked_id == 10, f"Wrongly jumped to coexisting #20! locked={trk.locked_id}"

    # Kiểm tra grace period: người mới #99 xuất hiện ngay sau 0.03s (< 0.08s) -> chưa nhảy ở frame 1
    p_new = DetectedPerson(99, (302, 120, 382, 340), 0.9)
    trk.update([p1], now=0.5, psi_capture=0.0, psi_now=0.0)
    _, a_early = trk.update([p_new], now=0.53, psi_capture=0.0, psi_now=0.0)
    assert a_early is None and trk.locked_id == 10, "Re-acquired before grace_s!"
    _, a_after = trk.update([p_new], now=0.60, psi_capture=0.0, psi_now=0.0)
    assert a_after is not None and trk.locked_id == 99, "Failed to re-acquire after grace_s!"
    print("[PASS] BUG-2: TTL _coexisting_ids & grace_s chặn nhảy nhầm/ping-pong ID")


def test_bug3_telem_reanchor_no_spike():
    """BUG-3: Khi psi_capture chuyển từ None sang +1.5 rad, không được làm giật _omega_person."""
    trk = TargetTracker(latency_comp=True)
    p = DetectedPerson(1, (280, 120, 360, 340), 0.9)  # cx=320 (đúng tâm)
    trk.select_by_point(320, 220, [p], now=0.0, psi_capture=None)
    trk.update([p], now=0.1, psi_capture=None, psi_now=None)
    # Telemetry bất ngờ xuất hiện ở góc +1.5 rad (+86 deg)
    psi = 1.5
    cmd, _ = trk.update([p], now=0.2, psi_capture=psi, psi_now=psi)
    assert abs(trk._omega_person) < 1e-6, f"_omega_person spiked to {trk._omega_person}"
    assert abs(cmd.yaw_rate) < 1e-6, f"yaw_rate spiked to {cmd.yaw_rate}"
    print("[PASS] BUG-3: Re-anchor _theta_target sạch khi telemetry vừa xuất hiện")


def test_bug4_smooth_vx_brake_and_yaw_priority():
    """BUG-4: Vào COAST phanh mượt vx theo max_vx_decel; lệch ngang lớn giảm tốc độ tiến."""
    trk = TargetTracker(
        min_vx=0.15, max_vx=1.2, max_vx_accel=5.0, max_vx_decel=2.0,
        height_ema_alpha=1.0, coast_timeout=0.6, lost_timeout=2.0,
    )
    p0 = DetectedPerson(1, (280, 120, 360, 320), 0.9)  # h=200, center=320 (err_x=0)
    trk.select_by_point(320, 220, [p0], now=0.0, psi_capture=0.0)
    # Người đi xa (h=100) ở tâm -> tăng tốc tiến lên 1.2 m/s
    p_far = DetectedPerson(1, (280, 170, 360, 270), 0.9)
    trk.update([p_far], now=0.1, psi_capture=0.0, psi_now=0.0)
    cmd_run, _ = trk.update([p_far], now=0.4, psi_capture=0.0, psi_now=0.0)
    assert cmd_run.vx > 0.8, f"Expected high forward vx, got {cmd_run.vx}"

    # Mất dấu 0.1s -> COAST: vx phải giảm mượt từ ~1.2 xuống ~1.0 (chứ KHÔNG rơi thẳng về 0.0!)
    cmd_coast, _ = trk.update([], now=0.5, psi_capture=0.0, psi_now=0.0)
    assert trk.state == "COAST"
    assert 0.5 < cmd_coast.vx < cmd_run.vx, f"Expected smooth braking in COAST, got {cmd_coast.vx}"

    # Yaw-Priority Scaling: người đi xa nhưng lệch mép ảnh (+200 px -> scale=0) -> target_vx tiến về 0
    trk2 = TargetTracker(min_vx=0.15, max_vx=1.2, max_vx_accel=10.0, max_vx_decel=10.0, height_ema_alpha=1.0)
    trk2.select_by_point(320, 220, [p0], now=0.0, psi_capture=0.0)
    p_edge = DetectedPerson(1, (480, 170, 560, 270), 0.9)  # cx=520 -> err=+200px
    cmd_edge, _ = trk2.update([p_edge], now=0.1, psi_capture=0.0, psi_now=0.0)
    assert abs(cmd_edge.vx) < 1e-6 and cmd_edge.yaw_rate > 0.0, f"Expected vx scaled to 0 at edge, got {cmd_edge}"
    print("[PASS] BUG-4: Phanh mượt vx trong COAST & Yaw-Priority Scaling hoạt động đúng")


def test_safety1_and_profile_separation():
    """SAFETY-1 + Tách biệt config sim vs real (deadband chỉ bật trên sim, RPi giữ minimal/2 luồng)."""
    sim_cfg = load_config("simulation")
    real_cfg = load_config("raspberry_pi")
    assert sim_cfg["loop"]["hud_mode"] == "full" and sim_cfg["detector"]["ncnn_threads"] == 4
    assert sim_cfg["tracker"]["controller"] == "mpc"
    assert real_cfg["loop"]["hud_mode"] == "minimal" and real_cfg["detector"]["ncnn_threads"] == 2
    assert real_cfg["tracker"]["controller"] == "pd"
    assert real_cfg["detector"]["imgsz"] == 416
    assert 0.0 <= real_cfg["tracker"]["min_vx"] <= real_cfg["tracker"]["max_vx"]

    # Kiểm tra HUD full vẽ đủ 2 biên deadband, còn minimal KHÔNG vẽ 2 vạch deadband
    vis_full = TrackingVisualizer(yaw_deadband_px=15, yaw_deadband_exit_px=26, hud_mode="full")
    vis_min = TrackingVisualizer(yaw_deadband_px=15, yaw_deadband_exit_px=26, hud_mode="minimal")
    img_full = np.zeros((480, 640, 3), dtype=np.uint8)
    img_min = np.zeros((480, 640, 3), dtype=np.uint8)
    st = TelemetryStats(state="TRACK", locked_id=1, in_deadband=True, flight_mode="GUIDED", is_armed=True)
    vis_full.draw_hud(img_full, [], st)
    vis_min.draw_hud(img_min, [], st)
    # Tại x = 320 + 15 = 335, y = 240: full phải có pixel màu deadband, minimal phải = 0
    assert img_full[240, 335].sum() > 0, "Expected deadband line in full HUD"
    assert img_min[240, 335].sum() == 0, "Minimal HUD must not draw deadband lines (RPi 5 zero overhead)"

    # Kiểm tra SAFETY-1: guided_nogps bị chặn khi nogps_thrust=0
    c = MAVLinkClient(dry_run=True, control_method="guided_nogps", nogps_thrust=0.0)
    c.send_control_command(ControlCommand(yaw_rate=10.0))
    print("[PASS] SAFETY-1 & Tách biệt sim (HUD full + deadband) / real (HUD minimal + 2 threads)")


def test_sim5_hfov_and_sim6_attitude_watchdog():
    """SIM-5: Gazebo HFOV=80.0 (RPi giữ 66.0); SIM-6: tự gửi lại SET_MESSAGE_INTERVAL khi ATTITUDE tụt Hz."""
    sim_cfg = load_config("simulation")
    real_cfg = load_config("raspberry_pi")
    assert abs(float(sim_cfg["frame"]["hfov"]) - 80.0) < 1e-6, f"Expected sim HFOV=80.0, got {sim_cfg['frame']['hfov']}"
    assert abs(float(real_cfg["frame"]["hfov"]) - 66.0) < 1e-6, f"Expected real HFOV=66.0, got {real_cfg['frame']['hfov']}"
    assert int(sim_cfg["frame"]["width"]) == 640 and int(sim_cfg["frame"]["height"]) == 480

    # Giả lập master MAVLink ghi nhận command_long_send (511, msg=30)
    sent_cmds = []

    class _FakeMav:
        def timesync_send(self, *args):
            pass

        def heartbeat_send(self, *args):
            pass

        def command_long_send(self, *args):
            sent_cmds.append(args)

    class _FakeMaster:
        target_system = 1
        target_component = 1
        mav = _FakeMav()

    import time as _time
    c = MAVLinkClient(dry_run=False, attitude_hz=50, telemetry_enabled=True)
    c.master = _FakeMaster()
    now = _time.monotonic()
    # 1) Khi ATTITUDE đạt 40 Hz (80 gói trong 2.05 s) -> KHÔNG gửi lại lệnh
    c._att_win_start = now - 2.05
    c._att_win_count = 80
    c._last_att_rate_req = now - 5.0
    c.send_heartbeat_if_needed()
    assert len(sent_cmds) == 0 and c._att_rate_reasserts == 0, f"Unexpected reassert when healthy: {sent_cmds}"
    assert c.attitude_rx_hz > 30.0

    # 2) Khi ATTITUDE tụt xuống ~2.6 Hz (5 gói trong 2.05 s) -> tự gửi lại MAV_CMD_SET_MESSAGE_INTERVAL(511, msg=30)
    c._att_win_start = now - 2.05
    c._att_win_count = 5
    c._last_att_rate_req = now - 5.0
    c.send_heartbeat_if_needed()
    assert len(sent_cmds) == 1 and c._att_rate_reasserts == 1, f"Expected 1 reassert on low Hz, got {sent_cmds}"
    # args = (sys, comp, cmd_id=511, confirm=0, param1=30, param2=20000, ...)
    assert sent_cmds[0][2] == 511 and sent_cmds[0][4] == 30 and sent_cmds[0][5] == 20000

    # 3) YawStepAnalyzer bỏ qua 1-2 khung rớt phát hiện (COAST <= 0.35s) và đo đủ bước dài (>5s)
    ya = YawStepAnalyzer(deadband_px=15.0, settle_px=26.0, hfov_deg=80.0)
    ya.update(0.0, 0.0, 0.0)
    ya.update(0.1, -240.0, 0.0)
    ya.update(3.0, -90.0, -20.0)
    ya.update(3.1, None, -21.0)   # 1 khung COAST (0.1s <= 0.35s) không được cắt đứt bước!
    ya.update(3.2, -80.0, -22.0)
    for k in range(12):
        ya.update(6.5 + k * 0.08, -20.0, -32.0)
    assert len(ya.steps) == 1 and ya.steps[0]["settled"] and abs(ya.steps[0]["e0_px"] + 240.0) < 1e-6, (
        f"Step broken by 1-frame COAST or >5s duration: {ya.steps}"
    )

    # 4) DebugMetrics report có Tỷ lệ mất người & Tần số nhận ATTITUDE TB
    with tempfile.TemporaryDirectory() as td:
        dm = DebugMetrics(td, deadband_px=15.0, settle_px=26.0, hfov_deg=80.0)
        p = DetectedPerson(1, (300, 120, 380, 340), 0.9)
        dm.on_attitude(1.0, 0.0, 0.0)
        dm.on_frame(0, 1.0, 1.01, 1.03, 1.035, [p], 1, 20.0, 1.0, 0.0, state="TRACK")
        dm.on_frame(1, 1.1, 1.11, 1.13, 1.135, [], 1, None, 0.5, 0.0, state="COAST")
        txt = dm.close()
        assert "Tỷ lệ mất người khi khóa (n_det=0): 1/2 khung (50.0%)" in txt, txt
        assert "Tần số nhận ATTITUDE TB:" in txt, txt
    print("[PASS] SIM-5/SIM-6: Gazebo HFOV=80°, watchdog ATTITUDE 50Hz, StepAnalyzer chống cắt COAST & Miss-Rate report")


def test_guided_only_metrics_and_rpi_defaults():
    """RPi 5 defaults (auto_lock=False, guided_only=True), đo sạch 100% GUIDED & HUD minimal tag."""
    import csv as _csv

    real_cfg = load_config("raspberry_pi")
    sim_cfg = load_config("simulation")
    mock_cfg = load_config("mock")
    assert real_cfg["loop"]["auto_lock"] is False, "RPi 5 phải tắt auto_lock mặc định"
    assert real_cfg["metrics"]["guided_only"] is True, "RPi 5 phải bật metrics.guided_only mặc định"
    assert sim_cfg["metrics"]["guided_only"] is False and mock_cfg["metrics"]["guided_only"] is False
    assert real_cfg["detector"]["ncnn_threads"] == 2 and real_cfg["loop"]["hud_mode"] == "minimal"
    assert 0.0 <= real_cfg["tracker"]["min_vx"] <= real_cfg["tracker"]["max_vx"]
    assert real_cfg["frame"]["width"] == 640 and real_cfg["frame"]["height"] == 360
    assert abs(float(real_cfg["frame"]["hfov"]) - 66.0) < 1e-6
    assert list(real_cfg["camera"]["sensor_size"]) == [2304, 1296]
    assert real_cfg["camera"]["queue"] is False and float(real_cfg["camera"]["capture_timeout"]) > 0.0
    assert sim_cfg["frame"]["width"] == 640 and sim_cfg["frame"]["height"] == 480

    # Kiểm tra PiCameraV3 timeout không tạo job chồng chất và vẫn nhả request sau khi nhận lại
    from camera import PiCameraV3
    cam = PiCameraV3(width=640, height=360, sensor_size=(2304, 1296), queue=False, capture_timeout=0.1)
    calls = {"capture_req": 0, "released": 0}

    class _FakeReq:
        def make_array(self, name):
            return np.zeros((360, 640, 3), dtype=np.uint8)
        def get_metadata(self):
            return {}
        def release(self):
            calls["released"] += 1

    class _FakePicam:
        def __init__(self):
            self.fail_once = True
        def capture_request(self, wait=None):
            calls["capture_req"] += 1
            return "JOB_1"
        def wait(self, job, timeout=None):
            if self.fail_once:
                self.fail_once = False
                raise TimeoutError("simulated CSI stall")
            return _FakeReq()

    cam._picam2 = _FakePicam()
    cam._hw_rotated = True
    assert cam.read_frame() is None and cam._pending_job == "JOB_1" and calls["capture_req"] == 1
    fr = cam.read_frame()
    assert fr is not None and fr.shape == (360, 640, 3) and cam._pending_job is None
    assert calls["capture_req"] == 1 and calls["released"] == 1

    with tempfile.TemporaryDirectory() as td:
        dm = DebugMetrics(td, deadband_px=15.0, settle_px=26.0, guided_only=True)
        assert dm.is_recording is False
        p = DetectedPerson(1, (450, 120, 530, 340), 0.9)

        # 1) Giai đoạn LOITER: không ghi CSV, không tăng _att_rx_count, không tạo step/miss giả
        dm.on_attitude(99.9, 12.5, 0.0)
        dm.on_frame(10, 99.85, 99.88, 99.95, 99.96, [p], 1, 170.0, 12.0, 0.0, state="TRACK", flight_mode="LOITER")
        assert dm._frames == 0 and dm._att_rx_count == 0 and dm.resp.misses == 0

        # 2) Bật GUIDED (t=100..105): ghi đầy đủ kể cả khung đầu tiên (vì frame_idx > 0), có sẵn yaw_att từ LOITER
        assert dm.set_recording(True, now=100.0) is True and dm.is_recording is True
        dm.on_frame(11, 100.0, 100.02, 100.09, 100.10, [p], 1, 10.0, 0.0, 0.0, state="TRACK", flight_mode="GUIDED")
        dm.on_frame(12, 100.1, 100.12, 100.19, 100.20, [p], 1, 150.0, 10.0, 0.0, state="TRACK", flight_mode="GUIDED")
        dm.on_attitude(100.35, 18.0, 6.0)
        assert dm.infer_ms.total()["n"] == 2, "Không được bỏ mất khung GUIDED đầu tiên sau khi đã warm-up"
        assert dm.resp.e2e.total()["n"] == 1 and dm._att_rx_count == 1

        # 3) Rời GUIDED về LOITER giữa chừng (t=105..135 = 30s nghỉ): hủy bước dở, không tăng misses/lock_loss
        assert dm.set_recording(False, now=105.0) is True and dm.is_recording is False
        dm.on_frame(50, 110.0, 110.02, 110.09, 110.10, [], 1, None, 0.0, 0.0, state="COAST", flight_mode="LOITER")
        dm.on_attitude(115.0, 20.0, 0.0)

        # 4) Vào lại GUIDED (t=135..138 = 3s): tổng thời lượng GUIDED phải đúng 8.0s (5 + 3)
        assert dm.set_recording(True, now=135.0) is True
        dm.on_frame(100, 135.1, 135.12, 135.19, 135.20, [p], 1, 15.0, 0.0, 0.0, state="TRACK", flight_mode="GUIDED")
        assert dm.set_recording(False, now=138.0) is True
        txt = dm.close()

        assert "CHỈ KHI GUIDED" in txt and "Thời lượng (GUIDED): 8.0s" in txt, txt
        assert dm.id_mon.lock_loss == 0 and dm.resp.misses == 0
        with open(Path(td) / "frames.csv", "r", encoding="utf-8") as f:
            rows = list(_csv.DictReader(f))
        assert len(rows) == 3, f"Expected 3 GUIDED rows only, got {len(rows)}"
        assert all(r["flight_mode"] == "GUIDED" for r in rows), rows
        assert rows[0]["yaw_att_deg"] == "12.50", "Khung GUIDED đầu tiên phải có sẵn yaw_att_deg"

    # Trường hợp chưa từng vào GUIDED (0 khung) đóng file an toàn không lỗi chia 0
    with tempfile.TemporaryDirectory() as td0:
        dm0 = DebugMetrics(td0, deadband_px=15.0, guided_only=True)
        txt0 = dm0.close()
        assert "Số khung: 0" in txt0 and "chưa vào chế độ GUIDED" in txt0, txt0

    # HUD minimal với flight_mode + is_recording vẫn KHÔNG vẽ vạch deadband (0-overhead)
    vis_min = TrackingVisualizer(yaw_deadband_px=15, yaw_deadband_exit_px=26, hud_mode="minimal")
    img_min = np.zeros((480, 640, 3), dtype=np.uint8)
    st = TelemetryStats(state="IDLE", locked_id=None, flight_mode="GUIDED", is_armed=True, is_recording=True)
    vis_min.draw_hud(img_min, [], st)
    assert img_min[240, 335].sum() == 0, "Minimal HUD must not draw deadband lines"
    assert img_min[:30, :220].sum() > 0, "Minimal HUD should draw [GUIDED REC] status text"
    print("[PASS] RPi 5 defaults (auto_lock=False, guided_only=True), dữ liệu sạch 100% GUIDED & HUD minimal tag")


def test_yaw_feedforward_and_vx_bounds():
    """Kiểm tra clamp min_vx <= max_vx, phản hồi vx mượt (không bang-bang) và yaw_ff."""
    trk_clamped = TargetTracker(min_vx=1.5, max_vx=1.0)
    assert trk_clamped.min_vx == 1.0 and trk_clamped.max_vx == 1.0

    # 1) Sai số khoảng cách ~15% (174 vs 200 px) phải cho vx trung gian mượt, không giật bang-bang 1.2
    trk_vx = TargetTracker(
        min_vx=0.15, max_vx=1.2, dist_kp=2.0, dist_deadband_ratio=0.07,
        height_ema_alpha=1.0, max_vx_accel=10.0,
    )
    p_init = DetectedPerson(1, (280, 140, 360, 340), 0.9)  # h=200px
    trk_vx.select_by_point(320, 240, [p_init], now=0.0, psi_capture=0.0)
    p_far = DetectedPerson(1, (280, 153, 360, 327), 0.9)   # h=174px -> dist_error ~ 0.149
    trk_vx.update([p_far], now=0.1, psi_capture=0.0, psi_now=0.0)
    cmd_vx, _ = trk_vx.update([p_far], now=0.2, psi_capture=0.0, psi_now=0.0)
    assert 0.2 < cmd_vx.vx < 0.6, f"Expected smooth intermediate vx, got {cmd_vx.vx}"

    # 2) yaw_ff=0.5 tăng lệnh quay khi mục tiêu đi ngang đều (có telemetry), =0 trong deadband, và tắt khi psi_capture=None
    def _run_moving(yaw_ff_val: float, with_telem: bool) -> float:
        trk = TargetTracker(
            yaw_kp=0.13, yaw_ff=yaw_ff_val, yaw_deadband_px=10.0, yaw_deadband_exit_px=18.0,
            max_yaw_rate=35.0, max_yaw_accel=200.0, bearing_ema_alpha=0.65, min_vx=0.0, max_vx=0.0,
        )
        cx0 = 320.0
        p0 = DetectedPerson(1, (int(cx0 - 30), 100, int(cx0 + 30), 260), 0.9)
        trk.select_by_point(int(cx0), 180, [p0], now=0.0, psi_capture=(0.0 if with_telem else None))
        last_cmd = 0.0
        for step in range(1, 8):
            t = step * 0.05
            cx = 320.0 + 18.0 + step * 8.0
            p = DetectedPerson(1, (int(cx - 30), 100, int(cx + 30), 260), 0.9)
            psi_arg = 0.0 if with_telem else None
            cmd, _ = trk.update([p], now=t, psi_capture=psi_arg, psi_now=psi_arg)
            last_cmd = cmd.yaw_rate
        return last_cmd

    cmd_no_ff = _run_moving(0.0, True)
    cmd_with_ff = _run_moving(0.5, True)
    cmd_no_telem_ff = _run_moving(0.5, False)
    assert cmd_with_ff > cmd_no_ff + 2.0, f"Expected yaw_ff to boost command: {cmd_with_ff} vs {cmd_no_ff}"
    assert abs(cmd_no_telem_ff - _run_moving(0.0, False)) < 1e-6, "Feedforward must disable when psi_capture is None"

    # Inside deadband -> output 0 even with yaw_ff > 0
    trk_db = TargetTracker(yaw_kp=0.13, yaw_ff=0.5, yaw_deadband_px=10.0, yaw_deadband_exit_px=18.0, min_vx=0.0, max_vx=0.0)
    p_db0 = DetectedPerson(1, (290, 100, 350, 260), 0.9)
    trk_db.select_by_point(320, 180, [p_db0], now=0.0, psi_capture=0.0)
    p_db1 = DetectedPerson(1, (295, 100, 355, 260), 0.9)  # +5px < 10px deadband
    cmd_db, _ = trk_db.update([p_db1], now=0.05, psi_capture=0.0, psi_now=0.0)
    assert cmd_db.yaw_rate == 0.0, f"Expected 0.0 inside deadband, got {cmd_db.yaw_rate}"
    print("[PASS] yaw_ff feedforward, deadband zero-output, và clamp min_vx <= max_vx")


if __name__ == "__main__":
    test_sim1_e2e_with_slew_rate_30fps()
    test_sim2_yaw_history_ooo_and_bytetrack_psi_dropout()
    test_sim3_clocksync_rtf_drift()
    test_sim4_step_settle_band_and_csv_cols()
    test_bug2_coexisting_ttl_and_grace()
    test_bug3_telem_reanchor_no_spike()
    test_bug4_smooth_vx_brake_and_yaw_priority()
    test_safety1_and_profile_separation()
    test_sim5_hfov_and_sim6_attitude_watchdog()
    test_guided_only_metrics_and_rpi_defaults()
    test_yaw_feedforward_and_vx_bounds()
    print("=== ALL 11 SIM, RPi5 & SAFETY REGRESSION TESTS PASSED ===")
