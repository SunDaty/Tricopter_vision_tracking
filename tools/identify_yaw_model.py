#!/usr/bin/env python3
"""
Công cụ nhận dạng mô hình vòng tốc độ Yaw (bậc 2 + trễ đầu vào) từ log `frames.csv`
sinh ra bởi `python3 main.py --sim --debug` hoặc `python3 main.py --real --debug`.

Sử dụng:
    python3 tools/identify_yaw_model.py logs/20261201_003911
    python3 tools/identify_yaw_model.py logs/20261125_234802/frames.csv logs/20261201_003911/frames.csv
"""
import argparse
import csv
import math
from pathlib import Path
import sys
import numpy as np


def _resolve_csv_paths(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            p = p / "frames.csv"
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp log: {p}")
        paths.append(p)
    return paths


def load_log_series(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_list, u_list, y_list = [], [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ys = row.get("yawspeed_att", "")
            tc = row.get("t_capture", "")
            yc = row.get("yaw_cmd", "")
            if not ys or not tc or not yc:
                continue
            t_list.append(float(tc))
            u_list.append(float(yc))
            y_list.append(float(ys))
    if len(t_list) < 20:
        raise ValueError(f"Tệp {csv_path} có quá ít mẫu hợp lệ ({len(t_list)} < 20).")
    t = np.asarray(t_list, dtype=float)
    return t - t[0], np.asarray(u_list, dtype=float), np.asarray(y_list, dtype=float)


def simulate_yaw_2nd_order(
    t: np.ndarray,
    u: np.ndarray,
    y0: float,
    K: float,
    wn: float,
    zeta: float,
    delay_s: float,
) -> np.ndarray:
    """Mô phỏng đáp ứng tốc độ yaw bậc 2 có trễ đầu vào theo chuỗi thời gian thực."""
    r = float(y0)
    rdot = 0.0
    out = np.empty_like(u)
    out[0] = r
    wn2 = wn * wn
    damp = 2.0 * zeta * wn

    for k in range(1, len(t)):
        dt = min(0.25, max(1e-3, float(t[k] - t[k - 1])))
        u_del = float(np.interp(t[k] - delay_s, t[: k + 1], u[: k + 1], left=0.0))
        n_sub = max(4, int(math.ceil(dt / 0.01)))
        h = dt / n_sub
        for _ in range(n_sub):
            rdd = wn2 * (K * u_del - r) - damp * rdot
            rdot += rdd * h
            r += rdot * h
        out[k] = r
    return out


def _pure_numpy_fit(datasets: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]) -> tuple[float, float, float, float, float]:
    """Tìm kiếm lưới thô + tinh chỉnh tọa độ thuần NumPy (dùng khi không có SciPy)."""
    def mse(K: float, wn: float, zeta: float, delay_s: float) -> float:
        err = 0.0
        n = 0
        for _, t, u, y in datasets:
            yh = simulate_yaw_2nd_order(t, u, y[0], K, wn, zeta, delay_s)
            err += float(np.sum((y - yh) ** 2))
            n += len(y)
        return err / max(1, n)

    best = (float("inf"), 1.0, 5.5, 0.8, 0.15)
    for delay_s in (0.05, 0.10, 0.15, 0.22, 0.30, 0.38):
        for K in (0.85, 1.05, 1.25, 1.50):
            for wn in (3.5, 5.0, 6.5, 8.5):
                for zeta in (0.25, 0.55, 0.90, 1.15):
                    val = mse(K, wn, zeta, delay_s)
                    if val < best[0]:
                        best = (val, K, wn, zeta, delay_s)

    best_mse, K, wn, zeta, delay_s = best
    steps = [0.10, 0.60, 0.15, 0.04]
    bounds = [(0.5, 2.0), (1.5, 16.0), (0.12, 1.8), (0.0, 0.55)]
    params = [K, wn, zeta, delay_s]
    for _ in range(4):
        for i in range(4):
            for sign in (-1.0, 1.0):
                cand = list(params)
                cand[i] = max(bounds[i][0], min(bounds[i][1], cand[i] + sign * steps[i]))
                val = mse(*cand)
                if val < best_mse:
                    best_mse = val
                    params = cand
        steps = [s * 0.5 for s in steps]
    return params[0], params[1], params[2], params[3], best_mse


def fit_yaw_model(datasets: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]) -> tuple[float, float, float, float, float]:
    def loss(params: np.ndarray) -> float:
        K, wn, zeta, delay_s = map(float, params)
        err = 0.0
        n = 0
        for _, t, u, y in datasets:
            yh = simulate_yaw_2nd_order(t, u, y[0], K, wn, zeta, delay_s)
            err += float(np.sum((y - yh) ** 2))
            n += len(y)
        return err / max(1, n)

    try:
        from scipy.optimize import minimize

        best_res = None
        for x0 in ([1.02, 5.5, 0.9, 0.13], [1.4, 5.0, 0.3, 0.30]):
            res = minimize(
                loss,
                x0,
                bounds=[(0.5, 2.0), (1.5, 16.0), (0.12, 1.8), (0.0, 0.55)],
                method="L-BFGS-B",
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        K, wn, zeta, delay_s = map(float, best_res.x)
        return K, wn, zeta, delay_s, float(best_res.fun)
    except ImportError:
        return _pure_numpy_fit(datasets)


def main():
    parser = argparse.ArgumentParser(description="Nhận dạng mô hình vòng tốc độ Yaw từ frames.csv")
    parser.add_argument("logs", nargs="+", help="Đường dẫn tới thư mục log hoặc tệp frames.csv")
    args = parser.parse_args()

    csv_paths = _resolve_csv_paths(args.logs)
    datasets = [(str(p), *load_log_series(p)) for p in csv_paths]

    K, wn, zeta, delay_s, mse_val = fit_yaw_model(datasets)
    rmse_all = math.sqrt(max(0.0, mse_val))

    print(f"=== KẾT QUẢ NHẬN DẠNG ({len(datasets)} log, RMSE chung = {rmse_all:.2f} deg/s) ===")
    for name, t, u, y in datasets:
        yh = simulate_yaw_2nd_order(t, u, y[0], K, wn, zeta, delay_s)
        rmse = float(np.sqrt(np.mean((y - yh) ** 2)))
        var_y = float(np.var(y))
        vaf = max(0.0, (1.0 - float(np.var(y - yh)) / max(1e-6, var_y)) * 100.0)
        print(f"  {name}: n={len(y)}, RMSE={rmse:.2f} deg/s, VAF={vaf:.1f}%")

    print("\nĐoạn YAML dán vào tracker.mpc.model:")
    print("    model:")
    print(f"      K: {K:.3f}")
    print(f"      wn: {wn:.3f}          # ~{wn / (2.0 * math.pi):.2f} Hz")
    print(f"      zeta: {zeta:.3f}")
    print(f"      delay_s: {delay_s:.3f}")


if __name__ == "__main__":
    sys.exit(main())
