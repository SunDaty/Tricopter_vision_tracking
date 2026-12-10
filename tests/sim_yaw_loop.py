#!/usr/bin/env python3
"""
Mô phỏng vòng kín điều khiển Yaw:
1. So sánh luật PD cũ vs luật PD mới (bù trễ, Hysteresis, Slew-Rate, COAST) trên mô hình Tricopter.
2. Đánh giá bộ điều khiển Linear MPC mới (YawMPC qua TargetTracker) trên:
   - Mô hình Gazebo SITL danh định (K=1.02, wn=5.78, zeta=1.0, delay=0.13s).
   - Mô hình Tricopter đuôi cộng hưởng (K=1.50, wn=5.03, zeta=0.25, delay=0.32s).
   - Bài toán bám người đi ngang đều (8 deg/s) & 8 tổ hợp sai lệch mô hình.
"""
from collections import deque
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from controller import PIDController
from detector import DetectedPerson
from ego_motion import BearingProjector, YawHistory
from tracker import TargetTracker


def simulate_legacy_pd_vs_new(use_new_law: bool):
    rng = np.random.default_rng(7)
    proj = BearingProjector(frame_width=640, hfov_deg=66.0)
    yh = YawHistory(keep_s=3.0)

    dt_sim = 0.01
    vision_period = 0.10
    vision_delay = 0.15
    fc_delay = 0.32
    wn = 2.0 * math.pi * 0.8
    zeta = 0.25
    fc_gain = 1.5

    psi_deg = 0.0
    yawspeed_deg_s = 0.0
    yaw_accel_deg_s2 = 0.0
    target_theta_deg = 24.0

    cmd_pipe = deque([0.0] * int(round(fc_delay / dt_sim)))
    pending_frames: deque[tuple[float, float, float]] = deque()

    if use_new_law:
        trk = TargetTracker(
            yaw_kp=0.08, yaw_kd=0.0, yaw_deadband_px=15.0, yaw_deadband_exit_px=26.0,
            max_yaw_rate=20.0, max_yaw_accel=60.0, latency_comp=True, coast_timeout=0.6,
            lost_timeout=3.0, reacquire_enabled=True,
        )
    else:
        old_pid = PIDController(kp=0.08, kd=0.01, deadband=15.0, output_limits=(-25.0, 25.0))

    locked = False
    cur_cmd = 0.0
    prev_cmd = 0.0
    cmd_drops_to_zero = 0
    overshoot_deg = 0.0
    settled_err_samples: list[float] = []
    cmd_changes: list[float] = []

    next_cap_t = 0.0
    for step in range(int(10.0 / dt_sim)):
        t = step * dt_sim
        if step % 2 == 0:
            yh.add(t, math.radians(psi_deg), math.radians(yawspeed_deg_s))

        if t + 1e-9 >= next_cap_t:
            pending_frames.append((t + vision_delay, t, psi_deg))
            next_cap_t += vision_period

        while pending_frames and t + 1e-9 >= pending_frames[0][0]:
            _, t_cap, psi_cap_true = pending_frames.popleft()
            dropped = locked and (rng.random() < 0.15)
            xc = proj.bearing_to_px(math.radians(target_theta_deg), math.radians(psi_cap_true))
            xc_noisy = xc + float(rng.normal(0.0, 3.0))
            dets = [] if dropped else [
                DetectedPerson(track_id=1, bbox=(int(xc_noisy - 35), 120, int(xc_noisy + 35), 340), conf=0.85)
            ]

            if use_new_law:
                psi_cap_est = yh.yaw_at(t_cap)
                psi_now_est = yh.latest(t)
                if not locked and dets:
                    trk.select_by_point(int(xc_noisy), 220, dets, now=t, psi_capture=psi_cap_est)
                    locked = True
                cmd, _ = trk.update(dets, now=t, psi_capture=psi_cap_est, psi_now=psi_now_est)
                cur_cmd = cmd.yaw_rate
            else:
                if not locked and dets:
                    locked = True
                if not dets:
                    old_pid.reset()
                    cur_cmd = 0.0
                else:
                    err_px = dets[0].center[0] - 320.0
                    cur_cmd = old_pid.compute(err_px, now=t)

            if abs(prev_cmd) > 2.0 and abs(cur_cmd) < 0.1:
                cmd_drops_to_zero += 1
            cmd_changes.append(abs(cur_cmd - prev_cmd))
            prev_cmd = cur_cmd

        delayed_cmd = cmd_pipe.popleft()
        cmd_pipe.append(cur_cmd)
        y_dd = (wn ** 2) * (fc_gain * delayed_cmd - yawspeed_deg_s) - 2.0 * zeta * wn * yaw_accel_deg_s2
        yaw_accel_deg_s2 += y_dd * dt_sim
        yawspeed_deg_s += yaw_accel_deg_s2 * dt_sim
        psi_deg += yawspeed_deg_s * dt_sim

        overshoot_deg = max(overshoot_deg, psi_deg - target_theta_deg)
        if t >= 4.0:
            settled_err_samples.append(psi_deg - target_theta_deg)

    return {
        "overshoot_deg": overshoot_deg,
        "overshoot_pct": overshoot_deg / target_theta_deg * 100.0,
        "cmd_drops": cmd_drops_to_zero,
        "mean_cmd_jump": float(np.mean(cmd_changes)),
        "steady_rmse_deg": float(np.sqrt(np.mean(np.square(settled_err_samples)))),
    }


def simulate_tracker(
    controller: str,
    plant: str = "gazebo",
    K_mult: float = 1.0,
    wn_mult: float = 1.0,
    delay_delta: float = 0.0,
    target_rate_deg_s: float = 0.0,
) -> dict:
    """Mô phỏng vòng kín dùng trực tiếp `TargetTracker(controller='pd'|'mpc')`."""
    rng = np.random.default_rng(7)
    if plant == "gazebo":
        hfov = 80.0
        v_period, v_delay = 0.08, 0.08
        nom_K, nom_wn, nom_zeta, nom_delay = 1.02, 5.78, 1.00, 0.13
        mpc_cfg = {
            "Ts": 0.08,
            "horizon": 15,
            "model": {"K": nom_K, "wn": nom_wn, "zeta": nom_zeta, "delay_s": nom_delay},
            "weights": {"q_e": 1.0, "q_r": 0.12, "r_u": 0.08, "s_du": 0.80, "P_N": 5.0},
        }
    else:
        hfov = 66.0
        v_period, v_delay = 0.10, 0.15
        nom_K, nom_wn, nom_zeta, nom_delay = 1.50, 2.0 * math.pi * 0.8, 0.25, 0.32
        mpc_cfg = {
            "Ts": 0.10,
            "horizon": 16,
            "model": {"K": nom_K, "wn": nom_wn, "zeta": nom_zeta, "delay_s": nom_delay},
            "weights": {"q_e": 1.0, "q_r": 0.35, "r_u": 0.25, "s_du": 2.50, "P_N": 4.0},
        }

    proj = BearingProjector(frame_width=640, hfov_deg=hfov)
    yh = YawHistory(keep_s=3.0)
    trk = TargetTracker(
        frame_width=640,
        frame_height=480,
        hfov_deg=hfov,
        yaw_kp=0.08,
        yaw_kd=0.0,
        yaw_deadband_px=15.0,
        yaw_deadband_exit_px=26.0,
        max_yaw_rate=20.0,
        max_yaw_accel=60.0,
        latency_comp=True,
        coast_timeout=0.6,
        lost_timeout=3.0,
        reacquire_enabled=True,
        controller=controller,
        mpc_cfg=mpc_cfg if controller == "mpc" else None,
    )

    dt_sim = 0.01
    fc_delay = max(0.02, nom_delay + delay_delta)
    wn = nom_wn * wn_mult
    fc_gain = nom_K * K_mult
    psi_deg = 0.0
    yawspeed = 0.0
    yaw_acc = 0.0
    target_0 = 24.0 if target_rate_deg_s == 0.0 else 0.0

    cmd_pipe = deque([0.0] * max(1, int(round(fc_delay / dt_sim))))
    pending: deque[tuple[float, float, float, float]] = deque()
    locked = False
    cur_cmd = 0.0
    prev_cmd = 0.0
    overshoot_deg = 0.0
    settle_t = 10.0
    settle_deg = math.degrees(math.atan(26.0 / proj.focal_px))
    errs: list[float] = []
    cmd_jumps: list[float] = []
    next_cap = 0.0

    for step in range(int(10.0 / dt_sim)):
        t = step * dt_sim
        tgt_deg = target_0 + target_rate_deg_s * t
        if step % 2 == 0:
            yh.add(t, math.radians(psi_deg), math.radians(yawspeed))

        if t + 1e-9 >= next_cap:
            pending.append((t + v_delay, t, psi_deg, tgt_deg))
            next_cap += v_period

        while pending and t + 1e-9 >= pending[0][0]:
            _, t_cap, psi_c, tgt_c = pending.popleft()
            dropped = locked and (rng.random() < 0.15)
            xc = proj.bearing_to_px(math.radians(tgt_c), math.radians(psi_c)) + float(rng.normal(0.0, 3.0))
            dets = [] if dropped else [
                DetectedPerson(track_id=1, bbox=(int(xc - 35), 120, int(xc + 35), 340), conf=0.85)
            ]
            psi_cap_est = yh.yaw_at(t_cap)
            psi_now_est = yh.latest(t)
            rate_now = yh.latest_rate(t)
            if not locked and dets:
                trk.select_by_point(int(xc), 220, dets, now=t, psi_capture=psi_cap_est)
                locked = True
            cmd, _ = trk.update(
                dets,
                now=t,
                psi_capture=psi_cap_est,
                psi_now=psi_now_est,
                yawspeed_now=rate_now,
            )
            cur_cmd = cmd.yaw_rate
            assert abs(cur_cmd) <= 20.0 + 1e-6, f"Rate bound exceeded: {cur_cmd}"
            cmd_jumps.append(abs(cur_cmd - prev_cmd))
            prev_cmd = cur_cmd

        delayed = cmd_pipe.popleft()
        cmd_pipe.append(cur_cmd)
        y_dd = (wn ** 2) * (fc_gain * delayed - yawspeed) - 2.0 * nom_zeta * wn * yaw_acc
        yaw_acc += y_dd * dt_sim
        yawspeed += yaw_acc * dt_sim
        psi_deg += yawspeed * dt_sim

        err_true = tgt_deg - psi_deg
        if target_rate_deg_s == 0.0:
            overshoot_deg = max(overshoot_deg, psi_deg - tgt_deg)
            if abs(err_true) > settle_deg:
                settle_t = t
        if t >= 4.0:
            errs.append(err_true)

    return {
        "overshoot_pct": overshoot_deg / 24.0 * 100.0,
        "settle_s": settle_t,
        "steady_rmse_deg": float(np.sqrt(np.mean(np.square(errs)))),
        "mean_cmd_jump": float(np.mean(cmd_jumps)),
    }


if __name__ == "__main__":
    old_m = simulate_legacy_pd_vs_new(use_new_law=False)
    new_m = simulate_legacy_pd_vs_new(use_new_law=True)
    print(
        f"Luật PD CŨ : overshoot={old_m['overshoot_deg']:.2f}° ({old_m['overshoot_pct']:.1f}%), "
        f"cmd_drops={old_m['cmd_drops']}, mean|dCmd|={old_m['mean_cmd_jump']:.2f}, steady_RMSE={old_m['steady_rmse_deg']:.2f}°"
    )
    print(
        f"Luật PD MỚI: overshoot={new_m['overshoot_deg']:.2f}° ({new_m['overshoot_pct']:.1f}%), "
        f"cmd_drops={new_m['cmd_drops']}, mean|dCmd|={new_m['mean_cmd_jump']:.2f}, steady_RMSE={new_m['steady_rmse_deg']:.2f}°"
    )
    assert new_m["overshoot_deg"] < old_m["overshoot_deg"]
    assert new_m["cmd_drops"] < old_m["cmd_drops"]
    assert new_m["mean_cmd_jump"] < old_m["mean_cmd_jump"]
    print("[PASS] Luật PD mới ổn định hơn luật PD cũ!")

    # So sánh PD mới vs Linear MPC trên Gazebo SITL
    gaz_pd = simulate_tracker("pd", "gazebo")
    gaz_mpc = simulate_tracker("mpc", "gazebo")
    gaz_pd_ramp = simulate_tracker("pd", "gazebo", target_rate_deg_s=8.0)
    gaz_mpc_ramp = simulate_tracker("mpc", "gazebo", target_rate_deg_s=8.0)
    print(
        f"[GAZEBO] PD : settle={gaz_pd['settle_s']:.2f}s OS={gaz_pd['overshoot_pct']:.1f}% | "
        f"MPC: settle={gaz_mpc['settle_s']:.2f}s OS={gaz_mpc['overshoot_pct']:.1f}%"
    )
    print(
        f"[GAZEBO RAMP 8°/s] PD RMSE={gaz_pd_ramp['steady_rmse_deg']:.2f}° | "
        f"MPC RMSE={gaz_mpc_ramp['steady_rmse_deg']:.2f}°"
    )
    assert gaz_mpc["overshoot_pct"] <= 5.0
    assert gaz_mpc["settle_s"] <= 0.75 * gaz_pd["settle_s"]
    assert gaz_mpc_ramp["steady_rmse_deg"] <= 0.65 * gaz_pd_ramp["steady_rmse_deg"]

    # So sánh trên mô hình Tricopter cộng hưởng (zeta=0.25, delay=0.32s)
    tri_mpc = simulate_tracker("mpc", "tricopter")
    tri_pd_ramp = simulate_tracker("pd", "tricopter", target_rate_deg_s=8.0)
    tri_mpc_ramp = simulate_tracker("mpc", "tricopter", target_rate_deg_s=8.0)
    print(
        f"[TRICOPTER] MPC: settle={tri_mpc['settle_s']:.2f}s OS={tri_mpc['overshoot_pct']:.1f}% | "
        f"RAMP RMSE PD={tri_pd_ramp['steady_rmse_deg']:.2f}° -> MPC={tri_mpc_ramp['steady_rmse_deg']:.2f}°"
    )
    assert tri_mpc["overshoot_pct"] <= 5.0
    assert tri_mpc_ramp["steady_rmse_deg"] <= 0.65 * tri_pd_ramp["steady_rmse_deg"]

    # Quét 8 tổ hợp sai lệch mô hình trên Gazebo SITL
    worst_os = 0.0
    for km in (0.7, 1.3):
        for wm in (0.75, 1.25):
            for dd in (-0.08, 0.08):
                mm = simulate_tracker("mpc", "gazebo", K_mult=km, wn_mult=wm, delay_delta=dd)
                worst_os = max(worst_os, mm["overshoot_pct"])
                assert mm["overshoot_pct"] < 15.0, f"Mismatch unstable: K*{km} wn*{wm} dd={dd} -> {mm}"
    print(f"[PASS] MPC vượt qua 8/8 tổ hợp sai lệch mô hình Gazebo (max OS={worst_os:.1f}% < 15%)!")
