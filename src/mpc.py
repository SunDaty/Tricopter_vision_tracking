# src/mpc.py
"""
Bộ điều khiển Dự báo Theo Mô hình Tuyến tính (Linear MPC) thuần NumPy cho vòng ngoài
hệ thống Tricopter bám người:
  - `BoxQPSolver`: Bộ giải Quadratic Programming dùng thuật toán ADMM (kiểu OSQP),
    tiền tính toán nghịch đảo ma trận KKT một lần khi khởi tạo -> thời gian giải < 1 ms.
  - `YawMPC`: Mô hình bậc 2 có trễ đầu vào + quan sát viên Luenberger cho gia tốc góc +
    bù trước vận tốc góc mục tiêu (`omega_p`) với ràng buộc cứng biên độ & gia tốc góc.
  - `DistanceMPC`: Điều khiển vận tốc tiến/lùi `vx` theo sai số cự ly quang học chuẩn hóa
    có ràng buộc gia tốc/phanh bất đối xứng và ưu tiên góc quay Yaw (Yaw-Priority).
"""
from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Optional
import numpy as np


@dataclass
class MPCInfo:
    """Thông tin chẩn đoán của một bước giải MPC."""
    solve_ms: float = 0.0
    iters: int = 0
    converged: bool = True
    pred_err: list[float] = field(default_factory=list)


def discretize_linear_system(
    A_c: np.ndarray,
    B_c: np.ndarray,
    E_c: np.ndarray,
    Ts: float,
    substeps: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rời rạc hóa hệ tuyến tính liên tục  x_dot = A_c x + B_c u + E_c w  bằng RK4 + quy tắc trung điểm.
    Không phụ thuộc scipy để chạy gọn trên Raspberry Pi 5.
    """
    A_c = np.asarray(A_c, dtype=float)
    B_c = np.asarray(B_c, dtype=float)
    E_c = np.asarray(E_c, dtype=float)
    nx = A_c.shape[0]
    n_sub = max(1, int(substeps))
    dt = float(Ts) / n_sub

    A_d = np.eye(nx, dtype=float)
    B_d = np.zeros((nx, B_c.shape[1]), dtype=float)
    E_d = np.zeros((nx, E_c.shape[1]), dtype=float)

    for _ in range(n_sub):
        k1 = A_c @ A_d
        k2 = A_c @ (A_d + 0.5 * dt * k1)
        k3 = A_c @ (A_d + 0.5 * dt * k2)
        k4 = A_c @ (A_d + dt * k3)
        A_next = A_d + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        mid = 0.5 * (A_d + A_next)
        B_d += (mid @ B_c) * dt
        E_d += (mid @ E_c) * dt
        A_d = A_next

    return A_d, B_d, E_d


def _build_augmented_delay(
    A_3: np.ndarray,
    B_3: np.ndarray,
    E_3: np.ndarray,
    delay_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mở rộng vector trạng thái thêm `delay_steps` lệnh trễ [u_{k-1}, ..., u_{k-d}]."""
    n_base = A_3.shape[0]
    d = max(0, int(delay_steps))
    if d == 0:
        return A_3.copy(), B_3.copy(), E_3.copy()

    nx = n_base + d
    Ad = np.zeros((nx, nx), dtype=float)
    Bd = np.zeros((nx, 1), dtype=float)
    Ed = np.zeros((nx, 1), dtype=float)

    Ad[:n_base, :n_base] = A_3
    Ed[:n_base, 0] = E_3[:, 0]
    Ad[:n_base, n_base + d - 1] = B_3[:, 0]
    Bd[n_base, 0] = 1.0
    for j in range(1, d):
        Ad[n_base + j, n_base + j - 1] = 1.0
    return Ad, Bd, Ed


def _build_prediction_matrices(
    Ad: np.ndarray,
    Bd: np.ndarray,
    Ed: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Xây dựng ma trận dự báo cô đặc X = Phi x0 + Gam U + Psi w cho k = 1..N."""
    nx = Ad.shape[0]
    N = int(horizon)
    Phi = np.zeros((N * nx, nx), dtype=float)
    Gam = np.zeros((N * nx, N), dtype=float)
    Psi = np.zeros((N * nx, 1), dtype=float)

    Ak = np.eye(nx, dtype=float)
    w_sum = np.zeros((nx, 1), dtype=float)
    cols: list[np.ndarray] = []

    for k in range(N):
        Ak = Ak @ Ad
        col_k = Bd.copy() if k == 0 else (Ad @ cols[-1])
        cols.append(col_k)
        w_sum = Ad @ w_sum + Ed

        r0, r1 = k * nx, (k + 1) * nx
        Phi[r0:r1, :] = Ak
        Psi[r0:r1, :] = w_sum
        for j in range(k + 1):
            Gam[r0:r1, j] = cols[k - j][:, 0]

    return Phi, Gam, Psi


class BoxQPSolver:
    """
    Giải bài toán tối ưu toàn phương có ràng buộc tuyến tính hộp:
        min_x  0.5 * x^T H x + f^T x
        s.t.   l <= A x <= u
    bằng ADMM tiền phân rã ma trận KKT (K_inv) một lần duy nhất.
    """
    def __init__(
        self,
        H: np.ndarray,
        A: np.ndarray,
        rho: Optional[float] = None,
        sigma: float = 1e-6,
        max_iter: int = 120,
        eps: float = 1e-4,
        alpha: float = 1.6,
    ):
        self.H = 0.5 * (np.asarray(H, dtype=float) + np.asarray(H, dtype=float).T)
        self.A = np.asarray(A, dtype=float)
        n = self.H.shape[0]
        if rho is None or float(rho) <= 0.0:
            eigs = np.linalg.eigvalsh(self.H)
            lam_min = max(1e-4, float(eigs[0]))
            lam_max = max(lam_min, float(eigs[-1]))
            self.rho = max(0.5, 3.0 * math.sqrt(lam_min * lam_max))
        else:
            self.rho = float(rho)
        self.sigma = max(1e-9, float(sigma))
        self.max_iter = max(1, int(max_iter))
        self.eps = max(1e-7, float(eps))
        self.eps_rel = min(1e-3, 10.0 * self.eps)
        self.alpha = max(1.0, min(1.8, float(alpha)))

        K_mat = self.H + self.sigma * np.eye(n) + self.rho * (self.A.T @ self.A)
        self.K_inv = np.linalg.inv(K_mat)
        self.AT = self.A.T

    def solve(
        self,
        f: np.ndarray,
        l: np.ndarray,
        u: np.ndarray,
        warm: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, bool, int, float]:
        """Giải QP trả về (x_opt, converged, iters, max_residual) bằng ADMM nới lỏng (alpha=1.6)."""
        n = self.H.shape[0]
        m = self.A.shape[0]
        f_vec = np.asarray(f, dtype=float)
        l_vec = np.asarray(l, dtype=float)
        u_vec = np.asarray(u, dtype=float)

        if not (np.all(np.isfinite(f_vec)) and np.all(np.isfinite(l_vec)) and np.all(np.isfinite(u_vec))):
            return np.zeros(n, dtype=float), False, 0, float("inf")

        x = np.zeros(n, dtype=float) if warm is None else np.asarray(warm, dtype=float).copy()
        if x.shape != (n,) or not np.all(np.isfinite(x)):
            x = np.zeros(n, dtype=float)

        z = np.clip(self.A @ x, l_vec, u_vec)
        y = np.zeros(m, dtype=float)
        rho, sig, alpha = self.rho, self.sigma, self.alpha
        f_norm = float(np.max(np.abs(f_vec)))
        res = float("inf")

        for it in range(1, self.max_iter + 1):
            rhs = sig * x - f_vec + self.AT @ (rho * z - y)
            x = self.K_inv @ rhs
            Ax = self.A @ x
            Ax_hat = alpha * Ax + (1.0 - alpha) * z
            z_new = np.clip(Ax_hat + y / rho, l_vec, u_vec)
            y = y + rho * (Ax_hat - z_new)

            r_prim = float(np.max(np.abs(Ax - z_new)))
            r_dual = float(rho * np.max(np.abs(self.AT @ (z_new - z))))
            res = max(r_prim, r_dual)
            z = z_new

            if not math.isfinite(res):
                return np.zeros(n, dtype=float), False, it, float("inf")

            tol_p = self.eps + self.eps_rel * max(float(np.max(np.abs(Ax))), float(np.max(np.abs(z_new))))
            tol_d = self.eps + self.eps_rel * max(float(np.max(np.abs(self.AT @ y))), f_norm)
            if r_prim <= tol_p and r_dual <= tol_d:
                return x, True, it, res

        converged = math.isfinite(res) and (res <= 1e-2)
        return x, converged, self.max_iter, res


class YawMPC:
    """
    Bộ điều khiển MPC tuyến tính cho vòng ngoài trục Yaw:
      - Đầu vào trạng thái: sai số góc `e_deg` (độ), tốc độ quay thực `r_deg_s` (độ/s),
        vận tốc góc của người `omega_p_deg_s` (độ/s).
      - Mô hình dự báo: vòng tốc độ yaw bậc 2 (wn, zeta, K) + trễ đầu vào `delay_s`.
      - Ràng buộc cứng: |u_k| <= u_max và |u_k - u_{k-1}| <= a_max * Ts.
    """
    def __init__(
        self,
        Ts: float = 0.08,
        horizon: int = 15,
        wn: float = 5.78,
        zeta: float = 1.00,
        K: float = 1.02,
        delay_s: float = 0.13,
        q_e: float = 1.0,
        q_r: float = 0.12,
        r_u: float = 0.08,
        s_du: float = 0.80,
        P_N: float = 5.0,
        u_max: float = 20.0,
        a_max: float = 60.0,
        obs_gain: float = 0.45,
        rho: Optional[float] = None,
        max_iter: int = 120,
        eps: float = 1e-4,
    ):
        self.Ts = max(0.02, float(Ts))
        self.N = max(3, int(horizon))
        self.wn = max(0.5, float(wn))
        self.zeta = max(0.05, float(zeta))
        self.K = max(0.1, float(K))
        self.delay_s = max(0.0, float(delay_s))
        self.u_max = max(0.0, float(u_max))
        self.a_max = max(0.1, float(a_max))
        self.obs_gain = max(0.0, min(1.0, float(obs_gain)))
        self.d = max(0, int(round(self.delay_s / self.Ts)))

        # Mô hình liên tục [e, r, rdot]
        Ac3 = np.array([
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -(self.wn ** 2), -2.0 * self.zeta * self.wn],
        ], dtype=float)
        Bc3 = np.array([[0.0], [0.0], [self.K * (self.wn ** 2)]], dtype=float)
        Ec3 = np.array([[1.0], [0.0], [0.0]], dtype=float)

        Ad3, Bd3, Ed3 = discretize_linear_system(Ac3, Bc3, Ec3, self.Ts)
        Ad, Bd, Ed = _build_augmented_delay(Ad3, Bd3, Ed3, self.d)
        self.nx = Ad.shape[0]

        Phi, Gam, Psi = _build_prediction_matrices(Ad, Bd, Ed, self.N)
        idx_e = [k * self.nx for k in range(self.N)]
        idx_r = [k * self.nx + 1 for k in range(self.N)]

        self.Phi_e, self.Gam_e, self.Psi_e = Phi[idx_e], Gam[idx_e], Psi[idx_e, 0]
        self.Phi_r, self.Gam_r, self.Psi_r = Phi[idx_r], Gam[idx_r], Psi[idx_r, 0]

        w_e = np.full(self.N, float(q_e), dtype=float)
        w_e[-1] = float(P_N)
        self.Qe = np.diag(w_e)
        self.Qr = np.diag(np.full(self.N, float(q_r), dtype=float))
        self.s_du = float(s_du)

        D = np.eye(self.N, dtype=float) - np.diag(np.ones(self.N - 1, dtype=float), -1)
        H = 2.0 * (
            self.Gam_e.T @ self.Qe @ self.Gam_e
            + self.Gam_r.T @ self.Qr @ self.Gam_r
            + float(r_u) * np.eye(self.N)
            + self.s_du * (D.T @ D)
        )
        A_qp = np.vstack([np.eye(self.N, dtype=float), D])
        self.qp = BoxQPSolver(H, A_qp, rho=rho, max_iter=max_iter, eps=eps)

        self._cmd_hist: deque[tuple[float, float]] = deque(maxlen=96)
        self._r_hat: float = 0.0
        self._rdot_hat: float = 0.0
        self._last_t: Optional[float] = None
        self._u_prev: float = 0.0
        self._U_warm: Optional[np.ndarray] = None

    @classmethod
    def from_dict(
        cls,
        cfg: Optional[dict],
        u_max: float = 20.0,
        a_max: float = 60.0,
    ) -> "YawMPC":
        c = cfg or {}
        m = c.get("model", {})
        w = c.get("weights", {})
        s = c.get("solver", {})
        return cls(
            Ts=float(c.get("Ts", 0.08)),
            horizon=int(c.get("horizon", 15)),
            wn=float(m.get("wn", 5.78)),
            zeta=float(m.get("zeta", 1.00)),
            K=float(m.get("K", 1.02)),
            delay_s=float(m.get("delay_s", 0.13)),
            q_e=float(w.get("q_e", 1.0)),
            q_r=float(w.get("q_r", 0.12)),
            r_u=float(w.get("r_u", 0.08)),
            s_du=float(w.get("s_du", 0.80)),
            P_N=float(w.get("P_N", 5.0)),
            u_max=float(u_max),
            a_max=float(a_max),
            rho=s.get("rho"),
            max_iter=int(s.get("max_iter", 120)),
            eps=float(s.get("eps", 1e-4)),
        )

    @property
    def u_prev(self) -> float:
        return self._u_prev

    def reset(self, u_init: float = 0.0):
        self._cmd_hist.clear()
        self._r_hat = 0.0
        self._rdot_hat = 0.0
        self._last_t = None
        self._u_prev = float(max(-self.u_max, min(self.u_max, u_init)))
        self._U_warm = None

    def record_applied(self, u_applied: float, now: float):
        """Đồng bộ lịch sử lệnh thực tế khi đang ở deadband hoặc chế độ fallback PD."""
        u_clamped = float(max(-self.u_max, min(self.u_max, u_applied)))
        self._u_prev = u_clamped
        self._U_warm = None
        self._last_t = float(now)
        if self._cmd_hist and now <= self._cmd_hist[-1][0]:
            self._cmd_hist[-1] = (float(now), u_clamped)
        else:
            self._cmd_hist.append((float(now), u_clamped))

    def _u_at(self, tq: float) -> float:
        if not self._cmd_hist:
            return 0.0
        ts = [p[0] for p in self._cmd_hist]
        us = [p[1] for p in self._cmd_hist]
        return float(np.interp(tq, ts, us, left=0.0, right=us[-1]))

    def _delayed_inputs(self, now: float) -> list[float]:
        return [self._u_at(now - i * self.Ts) for i in range(1, self.d + 1)]

    def step(
        self,
        e_deg: float,
        r_deg_s: float,
        omega_p_deg_s: float,
        now: Optional[float] = None,
    ) -> tuple[float, MPCInfo]:
        """Tính lệnh yaw_rate tối ưu (deg/s) và thông tin solver."""
        t_start = time.perf_counter()
        cur = float(now) if now is not None else time.monotonic()

        if self.u_max <= 0.0:
            self.record_applied(0.0, cur)
            return 0.0, MPCInfo(0.0, 0, True, [])

        dt_actual: Optional[float] = None
        if self._last_t is None or cur <= self._last_t:
            self._r_hat = float(r_deg_s)
            self._rdot_hat = 0.0
        else:
            dt = min(0.25, cur - self._last_t)
            dt_actual = dt
            u_del = self._u_at(cur - self.delay_s)
            n_sub = max(1, int(math.ceil(dt / 0.01)))
            h = dt / n_sub
            for _ in range(n_sub):
                rdd = (self.wn ** 2) * (self.K * u_del - self._r_hat) - 2.0 * self.zeta * self.wn * self._rdot_hat
                self._rdot_hat += rdd * h
                self._r_hat += self._rdot_hat * h
            innov = float(r_deg_s) - self._r_hat
            self._r_hat += self.obs_gain * innov
            self._rdot_hat += (self.obs_gain * self.wn * 0.5) * innov
            self._rdot_hat = max(-400.0, min(400.0, self._rdot_hat))
        self._last_t = cur

        x0 = np.array(
            [float(e_deg), float(r_deg_s), self._rdot_hat] + self._delayed_inputs(cur),
            dtype=float,
        )
        e_free = self.Phi_e @ x0 + self.Psi_e * float(omega_p_deg_s)
        r_err_free = (self.Phi_r @ x0 + self.Psi_r * float(omega_p_deg_s)) - float(omega_p_deg_s)

        f = 2.0 * (self.Gam_e.T @ (self.Qe @ e_free) + self.Gam_r.T @ (self.Qr @ r_err_free))
        f[0] -= 2.0 * self.s_du * self._u_prev

        dt_step = self.Ts if dt_actual is None else max(0.02, min(0.25, dt_actual))
        du_first = self.a_max * dt_step
        du_nom = self.a_max * self.Ts

        l_du = np.full(self.N, -du_nom, dtype=float)
        u_du = np.full(self.N, du_nom, dtype=float)
        l_du[0] = self._u_prev - du_first
        u_du[0] = self._u_prev + du_first

        l = np.concatenate([np.full(self.N, -self.u_max, dtype=float), l_du])
        u = np.concatenate([np.full(self.N, self.u_max, dtype=float), u_du])

        warm = None if self._U_warm is None else np.r_[self._U_warm[1:], self._U_warm[-1]]
        U, converged, iters, _ = self.qp.solve(f, l, u, warm=warm)

        u0_min = max(-self.u_max, l_du[0])
        u0_max = min(self.u_max, u_du[0])
        u0 = float(np.clip(U[0], u0_min, u0_max)) if converged else self._u_prev

        if converged:
            self._U_warm = U
            self._u_prev = u0
            self._cmd_hist.append((cur, u0))
            pred_e = (e_free + self.Gam_e @ U).tolist()
        else:
            pred_e = []

        solve_ms = (time.perf_counter() - t_start) * 1000.0
        return u0, MPCInfo(solve_ms=solve_ms, iters=iters, converged=converged, pred_err=pred_e)


class DistanceMPC:
    """
    Bộ điều khiển MPC tuyến tính cho trục tiến/lùi `vx` (m/s) dựa trên sai số cự ly
    quang học chuẩn hóa `z_err` (`ref_h / cur_h - 1`).
    Khi `v_max <= 0`, trả ngay `0.0 m/s` (an toàn tuyệt đối khi khóa kênh tiến/lùi).
    """
    def __init__(
        self,
        Ts: float = 0.10,
        horizon: int = 12,
        tau_v: float = 0.45,
        K_v: float = 1.0,
        c_z: float = 0.35,
        delay_s: float = 0.15,
        q_z: float = 2.2,
        q_v: float = 0.15,
        r_u: float = 0.10,
        s_du: float = 0.60,
        P_N: float = 5.0,
        v_max: float = 1.2,
        a_accel: float = 1.8,
        a_decel: float = 2.5,
        min_vx: float = 0.15,
        rho: Optional[float] = None,
        max_iter: int = 100,
        eps: float = 1e-4,
    ):
        self.Ts = max(0.02, float(Ts))
        self.N = max(3, int(horizon))
        self.tau_v = max(0.05, float(tau_v))
        self.K_v = max(0.1, float(K_v))
        self.c_z = max(0.05, float(c_z))
        self.delay_s = max(0.0, float(delay_s))
        self.v_max = max(0.0, float(v_max))
        self.a_accel = max(0.1, float(a_accel))
        self.a_decel = max(0.1, float(a_decel))
        self.min_vx = max(0.0, float(min_vx))
        self.d = max(0, int(round(self.delay_s / self.Ts)))

        # Trạng thái [z_err, v_act] + d lệnh trễ
        Ac2 = np.array([
            [0.0, -self.c_z],
            [0.0, -1.0 / self.tau_v],
        ], dtype=float)
        Bc2 = np.array([[0.0], [self.K_v / self.tau_v]], dtype=float)
        Ec2 = np.array([[1.0], [0.0]], dtype=float)

        Ad2, Bd2, Ed2 = discretize_linear_system(Ac2, Bc2, Ec2, self.Ts)
        Ad, Bd, Ed = _build_augmented_delay(Ad2, Bd2, Ed2, self.d)
        self.nx = Ad.shape[0]
        self._Ad2 = Ad2
        self._Bd2 = Bd2

        Phi, Gam, Psi = _build_prediction_matrices(Ad, Bd, Ed, self.N)
        idx_z = [k * self.nx for k in range(self.N)]
        idx_v = [k * self.nx + 1 for k in range(self.N)]
        self.Phi_z, self.Gam_z, self.Psi_z = Phi[idx_z], Gam[idx_z], Psi[idx_z, 0]
        self.Phi_v, self.Gam_v, self.Psi_v = Phi[idx_v], Gam[idx_v], Psi[idx_v, 0]

        w_z = np.full(self.N, float(q_z), dtype=float)
        w_z[-1] = float(P_N)
        self.Qz = np.diag(w_z)
        self.Qv = np.diag(np.full(self.N, float(q_v), dtype=float))
        self.s_du = float(s_du)

        D = np.eye(self.N, dtype=float) - np.diag(np.ones(self.N - 1, dtype=float), -1)
        H = 2.0 * (
            self.Gam_z.T @ self.Qz @ self.Gam_z
            + self.Gam_v.T @ self.Qv @ self.Gam_v
            + float(r_u) * np.eye(self.N)
            + self.s_du * (D.T @ D)
        )
        A_qp = np.vstack([np.eye(self.N, dtype=float), D])
        self.qp = BoxQPSolver(H, A_qp, rho=rho, max_iter=max_iter, eps=eps)

        self._cmd_hist: deque[tuple[float, float]] = deque(maxlen=64)
        self._v_hat: float = 0.0
        self._w_z: float = 0.0
        self._last_z: Optional[float] = None
        self._last_t: Optional[float] = None
        self._u_prev: float = 0.0
        self._U_warm: Optional[np.ndarray] = None

    @classmethod
    def from_dict(
        cls,
        cfg: Optional[dict],
        v_max: float = 0.0,
        a_accel: float = 1.8,
        a_decel: float = 2.5,
        min_vx: float = 0.15,
    ) -> "DistanceMPC":
        c = cfg or {}
        return cls(
            Ts=float(c.get("Ts", 0.10)),
            horizon=int(c.get("horizon", 12)),
            tau_v=float(c.get("tau_v", 0.45)),
            K_v=float(c.get("K_v", 1.0)),
            c_z=float(c.get("c_z", 0.35)),
            delay_s=float(c.get("delay_s", 0.15)),
            q_z=float(c.get("q_z", 2.2)),
            q_v=float(c.get("q_v", 0.15)),
            r_u=float(c.get("r_u", 0.10)),
            s_du=float(c.get("s_du", 0.60)),
            P_N=float(c.get("P_N", 5.0)),
            v_max=float(v_max),
            a_accel=float(a_accel),
            a_decel=float(a_decel),
            min_vx=float(min_vx),
        )

    @property
    def u_prev(self) -> float:
        return self._u_prev

    def reset(self, v_init: float = 0.0):
        self._cmd_hist.clear()
        self._v_hat = float(max(-self.v_max, min(self.v_max, v_init)))
        self._w_z = 0.0
        self._last_z = None
        self._last_t = None
        self._u_prev = self._v_hat
        self._U_warm = None

    def record_applied(self, v_applied: float, now: float):
        v_clamped = float(max(-self.v_max, min(self.v_max, v_applied)))
        self._u_prev = v_clamped
        self._v_hat = v_clamped
        self._U_warm = None
        self._last_t = float(now)
        if self._cmd_hist and now <= self._cmd_hist[-1][0]:
            self._cmd_hist[-1] = (float(now), v_clamped)
        else:
            self._cmd_hist.append((float(now), v_clamped))

    def _u_at(self, tq: float) -> float:
        if not self._cmd_hist:
            return 0.0
        ts = [p[0] for p in self._cmd_hist]
        us = [p[1] for p in self._cmd_hist]
        return float(np.interp(tq, ts, us, left=0.0, right=us[-1]))

    def _first_step_bounds(self, dt_step: float) -> tuple[float, float]:
        """Giới hạn gia tốc bất đối xứng (tăng tốc dùng a_accel, phanh/đảo chiều dùng a_decel)."""
        if self._u_prev > 1e-4:
            lo = self._u_prev - self.a_decel * dt_step
            hi = self._u_prev + self.a_accel * dt_step
        elif self._u_prev < -1e-4:
            lo = self._u_prev - self.a_accel * dt_step
            hi = self._u_prev + self.a_decel * dt_step
        else:
            lo = -self.a_accel * dt_step
            hi = self.a_accel * dt_step
        return lo, hi

    def step(
        self,
        z_err: float,
        now: Optional[float] = None,
        abs_yaw_err_px: float = 0.0,
    ) -> tuple[float, MPCInfo]:
        t_start = time.perf_counter()
        cur = float(now) if now is not None else time.monotonic()

        if self.v_max <= 0.0:
            self.record_applied(0.0, cur)
            return 0.0, MPCInfo(0.0, 0, True, [])

        dt_actual: Optional[float] = None
        if self._last_t is not None and cur > self._last_t:
            dt = min(0.5, cur - self._last_t)
            dt_actual = dt
            u_del = self._u_at(cur - self.delay_s)
            alpha_v = min(1.0, dt / self.tau_v)
            self._v_hat = self._v_hat + alpha_v * (self.K_v * u_del - self._v_hat)
            if self._last_z is not None and 0.02 <= dt <= 0.5:
                dz_inst = (float(z_err) - self._last_z) / dt
                wz_inst = max(-0.4, min(0.4, dz_inst + self.c_z * self._v_hat))
                self._w_z = 0.25 * wz_inst + 0.75 * self._w_z
        else:
            self._w_z = 0.0
        self._last_z = float(z_err)
        self._last_t = cur

        delayed = [self._u_at(cur - i * self.Ts) for i in range(1, self.d + 1)]
        x0 = np.array([float(z_err), self._v_hat] + delayed, dtype=float)
        z_free = self.Phi_z @ x0 + self.Psi_z * self._w_z
        v_free = self.Phi_v @ x0 + self.Psi_v * self._w_z

        f = 2.0 * (self.Gam_z.T @ (self.Qz @ z_free) + self.Gam_v.T @ (self.Qv @ v_free))
        f[0] -= 2.0 * self.s_du * self._u_prev

        dt_step = self.Ts if dt_actual is None else max(0.02, min(0.25, dt_actual))
        lo0, hi0 = self._first_step_bounds(dt_step)
        dv_nom = max(self.a_accel, self.a_decel) * self.Ts

        l_du = np.full(self.N, -dv_nom, dtype=float)
        u_du = np.full(self.N, dv_nom, dtype=float)
        l_du[0] = lo0
        u_du[0] = hi0

        l = np.concatenate([np.full(self.N, -self.v_max, dtype=float), l_du])
        u = np.concatenate([np.full(self.N, self.v_max, dtype=float), u_du])

        warm = None if self._U_warm is None else np.r_[self._U_warm[1:], self._U_warm[-1]]
        U, converged, iters, _ = self.qp.solve(f, l, u, warm=warm)

        u0_min = max(-self.v_max, lo0)
        u0_max = min(self.v_max, hi0)
        if not converged:
            solve_ms = (time.perf_counter() - t_start) * 1000.0
            return self._u_prev, MPCInfo(solve_ms=solve_ms, iters=iters, converged=False, pred_err=[])

        u0 = float(np.clip(U[0], u0_min, u0_max))
        # Bù quán tính tối thiểu khi đang có sai số ngoài deadband
        if abs(z_err) > 1e-4 and abs(u0) > 1e-3 and abs(u0) < self.min_vx:
            u0 = float(np.clip(math.copysign(self.min_vx, u0), u0_min, u0_max))

        # Yaw-Priority Scaling: giảm tốc tiến nếu mục tiêu còn lệch ngang lớn (giữ nguyên lùi)
        if u0 > 0.0 and abs_yaw_err_px > 80.0:
            scale = max(0.0, min(1.0, (180.0 - abs_yaw_err_px) / 100.0))
            u0 = float(np.clip(u0 * scale, u0_min, u0_max))

        self._U_warm = U
        self._u_prev = u0
        self._cmd_hist.append((cur, u0))
        pred_z = (z_free + self.Gam_z @ U).tolist()
        solve_ms = (time.perf_counter() - t_start) * 1000.0
        return u0, MPCInfo(solve_ms=solve_ms, iters=iters, converged=True, pred_err=pred_z)


if __name__ == "__main__":
    print("=== Kiểm thử độc lập: mpc.py (BoxQPSolver + YawMPC + DistanceMPC) ===")
    ympc = YawMPC(u_max=20.0, a_max=60.0)
    u_zero, info_zero = ympc.step(0.0, 0.0, 0.0, now=0.0)
    assert abs(u_zero) < 1e-6 and info_zero.converged
    print(f"[PASS] Điểm cân bằng: u0={u_zero:.4f} (solve={info_zero.solve_ms:.2f} ms)")

    u_pos, info_pos = ympc.step(20.0, 0.0, 0.0, now=0.08)
    assert 0.0 < u_pos <= 20.0 and info_pos.converged
    print(f"[PASS] Đáp ứng sai số dương (+20°): u0={u_pos:+.2f} deg/s (solve={info_pos.solve_ms:.2f} ms)")

    dmpc_locked = DistanceMPC(v_max=0.0)
    vx_locked, _ = dmpc_locked.step(0.4, now=0.0)
    assert vx_locked == 0.0

    dmpc = DistanceMPC(v_max=1.2, min_vx=0.15)
    vx_fwd, info_d = dmpc.step(0.35, now=0.1, abs_yaw_err_px=0.0)
    assert 0.0 < vx_fwd <= 1.2 and info_d.converged
    print(f"[PASS] DistanceMPC: locked={vx_locked:.2f}, active={vx_fwd:+.2f} m/s")
    print("=== Module mpc.py hoạt động tốt! ===")
