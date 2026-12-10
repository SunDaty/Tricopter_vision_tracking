#!/usr/bin/env python3
"""Kiểm thử đơn vị cho bộ giải QP ADMM, YawMPC, DistanceMPC và cơ chế fallback PD trong TargetTracker."""
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from detector import DetectedPerson
from mpc import BoxQPSolver, DistanceMPC, YawMPC
from tracker import TargetTracker


def test_equilibrium_and_sign():
    mpc = YawMPC(Ts=0.08, horizon=15, u_max=20.0, a_max=60.0)
    u0, info0 = mpc.step(0.0, 0.0, 0.0, now=0.0)
    assert info0.converged and abs(u0) < 1e-6, f"Expected 0 at equilibrium, got {u0}"

    mpc_pos = YawMPC(Ts=0.08, horizon=15, u_max=20.0, a_max=60.0)
    u_pos, ip = mpc_pos.step(15.0, 0.0, 0.0, now=0.08)
    assert ip.converged and u_pos > 0.0

    mpc_neg = YawMPC(Ts=0.08, horizon=15, u_max=20.0, a_max=60.0)
    u_neg, ineg = mpc_neg.step(-15.0, 0.0, 0.0, now=0.08)
    assert ineg.converged and u_neg < 0.0
    print(f"[PASS] Equilibrium & sign convention (u+={u_pos:+.2f}, u-={u_neg:+.2f})")


def test_constraints_and_slew_reversal():
    mpc = YawMPC(Ts=0.08, horizon=15, u_max=20.0, a_max=60.0)
    u_prev = 0.0
    t = 0.0
    for k in range(30):
        t += 0.08
        e = 60.0 if k < 12 else -60.0
        u0, info = mpc.step(e, 0.0, 0.0, now=t)
        assert info.converged
        assert abs(u0) <= 20.0 + 1e-6, f"Box constraint violated: {u0}"
        assert abs(u0 - u_prev) <= 60.0 * 0.08 + 1e-4, f"Slew violated: {u0} vs {u_prev}"
        u_prev = u0
    print("[PASS] Hard box |u|<=20 deg/s and slew |du|<=4.8 deg/step satisfied under ±60° reversal")


def test_disturbance_feedforward():
    mpc = YawMPC(Ts=0.08, horizon=15, u_max=20.0, a_max=60.0)
    u_ff, info = mpc.step(0.0, 0.0, 10.0, now=0.08)
    assert info.converged and u_ff > 0.5, f"Expected feedforward > 0.5 for omega_p=+10 deg/s, got {u_ff}"
    print(f"[PASS] Disturbance feedforward (e=0, omega_p=+10 deg/s -> u0={u_ff:+.2f} deg/s)")


def test_qp_solver_vs_scipy():
    try:
        from scipy.optimize import LinearConstraint, minimize
    except ImportError:
        print("[SKIP] SciPy không có sẵn -> bỏ qua đối chiếu SLSQP")
        return

    rng = np.random.default_rng(123)
    N = 15
    D = np.eye(N) - np.diag(np.ones(N - 1), -1)
    A = np.vstack([np.eye(N), D])
    M = rng.normal(size=(N, N))
    H = M.T @ M + 0.5 * np.eye(N)
    f = rng.normal(size=N) * 6.0
    l = np.concatenate([-20.0 * np.ones(N), np.r_[-4.8 + 7.5, -4.8 * np.ones(N - 1)]])
    u = np.concatenate([20.0 * np.ones(N), np.r_[4.8 + 7.5, 4.8 * np.ones(N - 1)]])

    qp = BoxQPSolver(H, A, max_iter=400, eps=1e-6)
    sol, ok, _iters, _ = qp.solve(f, l, u)
    assert ok
    res = minimize(
        lambda x: 0.5 * x @ H @ x + f @ x,
        np.zeros(N),
        jac=lambda x: H @ x + f,
        constraints=[LinearConstraint(A, l, u)],
        method="SLSQP",
        options={"ftol": 1e-10},
    )
    diff = float(np.max(np.abs(sol - res.x)))
    assert diff < 1e-3, f"ADMM diverged from SLSQP: max diff={diff}"
    print(f"[PASS] BoxQPSolver matches SciPy SLSQP (max diff={diff:.2e})")


def test_solve_speed_p99():
    mpc = YawMPC(Ts=0.08, horizon=15, u_max=20.0, a_max=60.0)
    times_ms = []
    t = 0.0
    for k in range(500):
        t += 0.08
        e = 18.0 * math.sin(0.5 * t)
        r = 10.0 * math.cos(0.5 * t)
        _, info = mpc.step(e, r, 4.0 * math.cos(0.3 * t), now=t)
        assert info.converged
        times_ms.append(info.solve_ms)
    p99 = float(np.percentile(times_ms, 99))
    mean_ms = float(np.mean(times_ms))
    assert p99 < 2.0, f"MPC solve P99 too slow: {p99:.3f} ms"
    print(f"[PASS] Solver benchmark 500 steps: mean={mean_ms:.3f} ms, P99={p99:.3f} ms (< 2.0 ms)")


def test_tracker_mpc_integration_and_fallback():
    trk = TargetTracker(
        frame_width=640,
        frame_height=480,
        hfov_deg=80.0,
        controller="mpc",
        latency_comp=True,
        yaw_deadband_px=15.0,
        yaw_deadband_exit_px=26.0,
        max_yaw_rate=20.0,
        max_yaw_accel=60.0,
    )
    p = DetectedPerson(1, (420, 120, 500, 360), 0.9)  # cx = 460 (+140px bên phải)
    trk.select_by_point(460, 240, [p], now=0.0, psi_capture=0.0)

    # 1. Đủ telemetry -> chạy MPC
    cmd1, _ = trk.update([p], now=0.08, psi_capture=0.0, psi_now=0.0, yawspeed_now=0.0)
    assert trk.ctrl_mode == "MPC" and cmd1.yaw_rate > 0.0

    # 2. Mất yawspeed_now hoặc psi_now -> fallback mượt sang PD-FB
    cmd_fb, _ = trk.update([p], now=0.16, psi_capture=0.02, psi_now=None, yawspeed_now=None)
    assert trk.ctrl_mode == "PD-FB" and math.isfinite(cmd_fb.yaw_rate)
    assert abs(cmd_fb.yaw_rate - cmd1.yaw_rate) <= 60.0 * 0.08 + 1e-4

    # 3. Telemetry phục hồi -> quay lại MPC không nhảy vọt
    cmd_rec, _ = trk.update([p], now=0.24, psi_capture=0.03, psi_now=0.04, yawspeed_now=0.05)
    assert trk.ctrl_mode == "MPC" and abs(cmd_rec.yaw_rate - cmd_fb.yaw_rate) <= 60.0 * 0.08 + 1e-4

    # 4. Trong deadband: giảm tốc rồi đứng yên 0.0
    p_center = DetectedPerson(1, (280, 120, 360, 360), 0.9)  # cx = 320
    for k in range(15):
        cmd_db, _ = trk.update(
            [p_center],
            now=0.32 + k * 0.08,
            psi_capture=0.4,
            psi_now=0.4,
            yawspeed_now=0.0,
        )
    assert abs(cmd_db.yaw_rate) < 1e-6
    print("[PASS] TargetTracker(controller='mpc') + bumpless PD-FB fallback + deadband hold")


def test_distance_mpc():
    d_locked = DistanceMPC(v_max=0.0)
    vx0, i0 = d_locked.step(0.5, now=0.0)
    assert vx0 == 0.0 and i0.iters == 0

    dmpc = DistanceMPC(v_max=1.2, a_accel=1.8, a_decel=2.5, min_vx=0.15)
    vx_f, inf_f = dmpc.step(0.35, now=0.1, abs_yaw_err_px=0.0)
    assert inf_f.converged and 0.15 <= vx_f <= 1.2
    # Kiểm tra slew khi đảo chiều sang lùi (người quá gần -> z_err < 0)
    vx_b, inf_b = dmpc.step(-0.40, now=0.2, abs_yaw_err_px=0.0)
    assert inf_b.converged and (vx_f - vx_b) <= 2.5 * 0.1 + 1e-4
    # Tích hợp trong TargetTracker(controller='mpc', max_vx=1.0)
    trk = TargetTracker(controller="mpc", max_vx=1.0, min_vx=0.15, height_ema_alpha=1.0)
    p0 = DetectedPerson(1, (280, 140, 360, 340), 0.9)  # h=200
    trk.select_by_point(320, 240, [p0], now=0.0, psi_capture=0.0)
    p_far = DetectedPerson(1, (295, 190, 345, 290), 0.9)  # h=100 -> tiến (cần 2 frame qua lọc Median-3)
    trk.update([p_far], now=0.1, psi_capture=0.0, psi_now=0.0, yawspeed_now=0.0)
    cmd_v, _ = trk.update([p_far], now=0.2, psi_capture=0.0, psi_now=0.0, yawspeed_now=0.0)
    assert cmd_v.vx > 0.0

    p_close = DetectedPerson(1, (260, 90, 380, 390), 0.9)  # h=300 -> giảm tốc mượt rồi lùi
    trk.update([p_close], now=0.3, psi_capture=0.0, psi_now=0.0, yawspeed_now=0.0)
    trk.update([p_close], now=0.4, psi_capture=0.0, psi_now=0.0, yawspeed_now=0.0)
    cmd_back, _ = trk.update([p_close], now=0.5, psi_capture=0.0, psi_now=0.0, yawspeed_now=0.0)
    assert cmd_back.vx < 0.0
    print(f"[PASS] DistanceMPC lock & active tracking (vx_fwd={vx_f:+.2f}, trk_fwd={cmd_v.vx:+.2f}, trk_back={cmd_back.vx:+.2f} m/s)")


if __name__ == "__main__":
    test_equilibrium_and_sign()
    test_constraints_and_slew_reversal()
    test_disturbance_feedforward()
    test_qp_solver_vs_scipy()
    test_solve_speed_p99()
    test_tracker_mpc_integration_and_fallback()
    test_distance_mpc()
    print("=== ALL YAW & DISTANCE MPC TESTS PASSED ===")
