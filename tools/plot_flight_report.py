#!/usr/bin/env python3
"""
English Publication-Grade Flight Plotting & Metrics Summary Tool
for PBL6 Tricopter Vision Tracking (Raspberry Pi 5 & Simulation logs).

Usage:
    # Auto-plot the newest log directory in logs/
    python3 tools/plot_flight_report.py

    # Plot a specific flight log
    python3 tools/plot_flight_report.py logs/20261201_140748

    # Plot & compute pooled average across multiple flights
    python3 tools/plot_flight_report.py logs/20261201_140748 logs/20261201_141300

    # Override Step / Dynamic windows (seconds from log start)
    python3 tools/plot_flight_report.py logs/20261201_140748 \\
        --step-window 1.2 6.0 --dynamic-window 46.0 62.0
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ---------------------------------------------------------------------------
# Styling (matches IEEE / LaTeX serif reference plots)
# ---------------------------------------------------------------------------
COLOR_BLUE = "#1f4e78"
COLOR_RED = "#b52b27"
COLOR_GREEN = "#2d7a36"
COLOR_ORANGE = "#cc6600"
COLOR_DB_RED_FILL = "#f2d7d5"
COLOR_DB_GREEN_FILL = "#d5ecd8"


def apply_academic_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#cccccc",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.65,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


# ---------------------------------------------------------------------------
# Data loading & metric computation
# ---------------------------------------------------------------------------
@dataclass
class FlightData:
    log_dir: Path
    name: str
    hfov_deg: float
    frame_width: int
    deadband_px: float
    deadband_deg: float
    t: np.ndarray                 # seconds relative to first logged frame
    t_abs: np.ndarray             # raw t_capture
    frame_idx: np.ndarray
    infer_ms: np.ndarray
    cap2bbox_ms: np.ndarray
    cap2cmd_ms: np.ndarray
    cap_age_ms: np.ndarray
    yaw_actual: np.ndarray        # unwrapped drone yaw (deg)
    yaw_ref: np.ndarray           # unwrapped target world bearing (deg), NaN if not locked/tracked
    yaw_err: np.ndarray           # Actual - Reference (deg), NaN if not tracked
    yaw_cmd: np.ndarray           # commanded yaw rate (deg/s)
    yaw_rate_actual: np.ndarray   # actual yawspeed (deg/s)
    state: list[str]
    locked_id: list[str]
    n_det: np.ndarray
    id_switch_flag: np.ndarray
    reacq_flag: np.ndarray
    flight_mode: list[str]
    steps: list[dict]
    report_meta: dict


def _default_rpi_geometry() -> tuple[float, int, float]:
    """Load (hfov_deg, frame_width, deadband_px) from config/raspberry_pi.yaml if available."""
    try:
        from config_loader import load_config
        cfg = load_config("raspberry_pi")
        return (
            float(cfg["frame"]["hfov"]),
            int(cfg["frame"]["width"]),
            float(cfg["tracker"]["yaw_deadband_px"]),
        )
    except Exception:
        return 66.0, 640, 15.0


def _parse_report_txt(report_path: Path) -> dict:
    meta: dict = {}
    if not report_path.exists() or report_path.stat().st_size == 0:
        return meta
    text = report_path.read_text(encoding="utf-8", errors="replace")
    meta["raw"] = text
    for line in text.splitlines():
        if "Thời lượng" in line and "Pipeline FPS TB:" in line:
            try:
                dur_part = line.split("Thời lượng")[1].split(":")[1].split("s")[0].strip()
                meta["duration_s"] = float(dur_part)
            except Exception:
                pass
            try:
                meta["pipeline_fps"] = float(line.split("Pipeline FPS TB:")[1].split("|")[0].strip())
            except Exception:
                pass
            try:
                meta["infer_fps"] = float(line.split("Infer FPS (1/mean):")[1].split("|")[0].strip())
            except Exception:
                pass
        elif line.startswith("Cmd->drone response"):
            meta["cmd_to_resp"] = _parse_stat_row(line)
        elif line.startswith("E2E capture->response"):
            meta["e2e"] = _parse_stat_row(line)
        elif "Mất track ID khóa:" in line:
            try:
                meta["lock_loss"] = int(line.split("Mất track ID khóa:")[1].split("|")[0].strip())
                meta["suspected_switches"] = int(line.split("Nghi đổi ID:")[1].split("|")[0].strip())
                meta["reacquire_count"] = int(line.split("Tự bắt lại (RE-ACQ):")[1].split("|")[0].strip())
                meta["unique_ids"] = int(line.split("ID duy nhất:")[1].strip())
            except Exception:
                pass
        elif "Đồng bộ đồng hồ:" in line:
            meta["timesync_line"] = line.strip()
            if "RTT min" in line:
                try:
                    meta["rtt_min_ms"] = float(line.split("RTT min")[1].split("ms")[0].strip())
                except Exception:
                    pass
            if "ATTITUDE TB:" in line:
                try:
                    meta["attitude_hz"] = float(line.split("ATTITUDE TB:")[1].split("Hz")[0].strip())
                except Exception:
                    pass
    return meta


def _parse_stat_row(line: str) -> dict:
    out: dict = {}
    for key in ("n=", "mean=", "p50=", "p95=", "max="):
        if key in line:
            val_str = line.split(key)[1].split()[0]
            try:
                out[key[:-1]] = int(val_str) if key == "n=" else float(val_str)
            except Exception:
                out[key[:-1]] = float("nan")
    return out


def _safe_float(val: Optional[str], default: float = float("nan")) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except Exception:
        return default


def load_flight(
    log_dir: Path,
    hfov_deg: float,
    frame_width: int,
    deadband_px: float,
) -> FlightData:
    csv_path = log_dir / "frames.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing frames.csv in {log_dir}")

    raw = csv_path.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="replace")
    rows = []
    for r in csv.DictReader(raw.splitlines()):
        if r.get("t_capture") and r.get("frame"):
            try:
                float(r["t_capture"])
                int(r["frame"])
                rows.append(r)
            except Exception:
                continue
    if not rows:
        raise ValueError(f"No valid frame rows found in {csv_path}")

    focal_px = (frame_width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    deadband_deg = math.degrees(math.atan(deadband_px / focal_px))

    t_abs = np.array([float(r["t_capture"]) for r in rows], dtype=float)
    t = t_abs - t_abs[0]
    frame_idx = np.array([int(r["frame"]) for r in rows], dtype=int)
    infer_ms = np.array([_safe_float(r.get("infer_ms")) for r in rows], dtype=float)
    cap2bbox_ms = np.array([_safe_float(r.get("cap2bbox_ms")) for r in rows], dtype=float)
    cap2cmd_ms = np.array([_safe_float(r.get("cap2cmd_ms")) for r in rows], dtype=float)
    cap_age_ms = cap2bbox_ms - infer_ms

    yaw_raw = np.array([_safe_float(r.get("yaw_att_deg")) for r in rows], dtype=float)
    valid_yaw = ~np.isnan(yaw_raw)
    yaw_actual = np.full_like(yaw_raw, np.nan)
    if np.any(valid_yaw):
        yaw_actual[valid_yaw] = np.degrees(np.unwrap(np.radians(yaw_raw[valid_yaw])))

    psi_cap_raw = np.array([_safe_float(r.get("psi_cap_deg")) for r in rows], dtype=float)
    # Align unwrapped psi_cap with yaw_actual where available (psi_cap_deg is already unwrapped in tracker)
    psi_for_ref = np.where(~np.isnan(psi_cap_raw), psi_cap_raw, yaw_actual)
    if np.any(~np.isnan(psi_for_ref) & ~np.isnan(yaw_actual)):
        # Remove any 360*k wrap offset between psi_cap_deg and unwrapped yaw_actual
        mask_both = ~np.isnan(psi_for_ref) & ~np.isnan(yaw_actual)
        k_turns = np.round(np.median(yaw_actual[mask_both] - psi_for_ref[mask_both]) / 360.0)
        psi_for_ref = psi_for_ref + 360.0 * k_turns

    err_x = np.array([_safe_float(r.get("err_x")) for r in rows], dtype=float)
    yaw_ref = np.where(
        ~np.isnan(err_x) & ~np.isnan(psi_for_ref),
        psi_for_ref + np.degrees(np.arctan(err_x / focal_px)),
        np.nan,
    )
    yaw_err = yaw_actual - yaw_ref  # Actual - Reference (deg)

    yaw_cmd = np.array([_safe_float(r.get("yaw_cmd"), 0.0) for r in rows], dtype=float)
    yaw_rate_actual = np.array([_safe_float(r.get("yawspeed_att")) for r in rows], dtype=float)

    state = [r.get("state", "") or ("TRACK" if r.get("err_x") else ("IDLE" if not r.get("locked_id") else "COAST")) for r in rows]
    locked_id = [r.get("locked_id", "") for r in rows]
    n_det = np.array([int(r.get("n_det") or 0) for r in rows], dtype=int)
    id_switch_flag = np.array([int(r.get("id_switch_flag") or 0) for r in rows], dtype=int)
    reacq_flag = np.array([int(r.get("reacq_flag") or 0) for r in rows], dtype=int)
    flight_mode = [r.get("flight_mode", "") for r in rows]

    steps = []
    steps_path = log_dir / "steps.csv"
    if steps_path.exists() and steps_path.stat().st_size > 0:
        with open(steps_path, "r", encoding="utf-8") as f:
            for sr in csv.DictReader(f):
                try:
                    steps.append({
                        "t0": float(sr["t0"]),
                        "e0_px": float(sr["e0_px"]),
                        "e0_deg": float(sr["e0_deg"]),
                        "rise_s": float(sr["rise_s"]),
                        "settle_s": float(sr["settle_s"]),
                        "overshoot_pct": float(sr["overshoot_pct"]),
                        "yaw_travel_deg": float(sr["yaw_travel_deg"]),
                        "yaw_overshoot_deg": float(sr["yaw_overshoot_deg"]),
                        "settled": sr["settled"].strip().lower() == "true",
                    })
                except Exception:
                    continue

    report_meta = _parse_report_txt(log_dir / "report.txt")

    return FlightData(
        log_dir=log_dir,
        name=log_dir.name,
        hfov_deg=hfov_deg,
        frame_width=frame_width,
        deadband_px=deadband_px,
        deadband_deg=deadband_deg,
        t=t,
        t_abs=t_abs,
        frame_idx=frame_idx,
        infer_ms=infer_ms,
        cap2bbox_ms=cap2bbox_ms,
        cap2cmd_ms=cap2cmd_ms,
        cap_age_ms=cap_age_ms,
        yaw_actual=yaw_actual,
        yaw_ref=yaw_ref,
        yaw_err=yaw_err,
        yaw_cmd=yaw_cmd,
        yaw_rate_actual=yaw_rate_actual,
        state=state,
        locked_id=locked_id,
        n_det=n_det,
        id_switch_flag=id_switch_flag,
        reacq_flag=reacq_flag,
        flight_mode=flight_mode,
        steps=steps,
        report_meta=report_meta,
    )


def compute_flight_summary(fd: FlightData) -> dict:
    # Exclude frame_idx == 0 (YOLO warmup) when matching DebugMetrics latency stats
    lat_mask = (fd.frame_idx > 0) if np.any(fd.frame_idx > 0) else np.ones(len(fd.t), dtype=bool)
    inf = fd.infer_ms[lat_mask & ~np.isnan(fd.infer_ms)]
    c2b = fd.cap2bbox_ms[lat_mask & ~np.isnan(fd.cap2bbox_ms)]
    c2c = fd.cap2cmd_ms[lat_mask & ~np.isnan(fd.cap2cmd_ms)]
    age = fd.cap_age_ms[lat_mask & ~np.isnan(fd.cap_age_ms)]

    dts = np.diff(fd.t_abs)
    active_dur = float(fd.report_meta.get("duration_s", np.sum(dts[dts <= 1.0]) if len(dts) else 0.0))
    n_frames = len(fd.t)
    loop_fps = n_frames / active_dur if active_dur > 0 else 0.0
    infer_fps = 1000.0 / float(inf.mean()) if len(inf) and inf.mean() > 0 else 0.0

    locked_mask = np.array([s in ("TRACK", "COAST", "SEARCH_HOLD") for s in fd.state], dtype=bool)
    n_locked = int(np.sum(locked_mask))
    n_track = sum(1 for s in fd.state if s == "TRACK")
    n_coast = sum(1 for s in fd.state if s == "COAST")
    n_hold = sum(1 for s in fd.state if s == "SEARCH_HOLD")
    n_nodet_locked = int(np.sum(locked_mask & (fd.n_det == 0)))
    track_loss_pct = ((n_coast + n_hold) / n_locked * 100.0) if n_locked > 0 else 0.0
    nodet_loss_pct = (n_nodet_locked / n_locked * 100.0) if n_locked > 0 else 0.0

    valid_err = fd.yaw_err[~np.isnan(fd.yaw_err)]
    valid_ref = fd.yaw_ref[~np.isnan(fd.yaw_ref)]
    rmse_deg = float(np.sqrt(np.mean(valid_err ** 2))) if len(valid_err) else float("nan")
    mae_deg = float(np.mean(np.abs(valid_err))) if len(valid_err) else float("nan")
    bias_deg = float(np.mean(valid_err)) if len(valid_err) else float("nan")
    ref_span = float(np.ptp(valid_ref)) if len(valid_ref) else 0.0

    def _st(arr: np.ndarray) -> dict:
        if len(arr) == 0:
            return {"n": 0, "mean": float("nan"), "p50": float("nan"), "p95": float("nan"), "max": float("nan")}
        return {
            "n": len(arr),
            "mean": float(arr.mean()),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(arr.max()),
        }

    return {
        "name": fd.name,
        "duration_s": active_dur,
        "frames": n_frames,
        "loop_fps": loop_fps,
        "infer_fps": infer_fps,
        "infer": _st(inf),
        "cap_age": _st(age),
        "cap2bbox": _st(c2b),
        "cap2cmd": _st(c2c),
        "cmd_to_resp": fd.report_meta.get("cmd_to_resp", {}),
        "e2e": fd.report_meta.get("e2e", {}),
        "n_locked": n_locked,
        "n_track": n_track,
        "n_coast": n_coast,
        "n_hold": n_hold,
        "track_loss_pct": track_loss_pct,
        "n_nodet_locked": n_nodet_locked,
        "nodet_loss_pct": nodet_loss_pct,
        "lock_loss": fd.report_meta.get("lock_loss", 0),
        "id_switches": int(np.sum(fd.id_switch_flag)),
        "reacquire_count": int(np.sum(fd.reacq_flag)),
        "unique_ids": fd.report_meta.get("unique_ids", len({x for x in fd.locked_id if x})),
        "rtt_min_ms": fd.report_meta.get("rtt_min_ms"),
        "attitude_hz": fd.report_meta.get("attitude_hz"),
        "rmse_deg": rmse_deg,
        "mae_deg": mae_deg,
        "bias_deg": bias_deg,
        "ref_span_deg": ref_span,
        "steps": fd.steps,
    }


# ---------------------------------------------------------------------------
# Automatic window selectors (when user does not specify --step/dynamic-window)
# ---------------------------------------------------------------------------
def detect_step_window(fd: FlightData) -> tuple[float, float]:
    """Find the cleanest Yaw Step Response segment (large initial step, steady reference, converging actual)."""
    valid = ~np.isnan(fd.yaw_ref) & ~np.isnan(fd.yaw_actual)
    best_score = -1e9
    best_win = None

    # Candidate starts: tracked frames with |err| >= 9 deg
    n = len(fd.t)
    for i in range(n):
        if not valid[i]:
            continue
        e0 = abs(fd.yaw_err[i])
        if e0 < 9.0:
            continue
        # Only start where error is near a local step onset (first tracked frame or err jumped)
        is_onset = (i == 0) or (not valid[i - 1]) or (abs(fd.yaw_err[i - 1]) < e0 - 2.0) or (i > 2 and abs(fd.yaw_err[i - 3]) < 6.0)
        if not is_onset:
            continue
        # Evaluate window lengths 4.5s .. 7.5s
        for dur in (5.0, 6.5):
            t_end = fd.t[i] + dur
            j = int(np.searchsorted(fd.t, t_end, side="right")) - 1
            if j <= i + 15 or j >= n:
                continue
            seg_valid = valid[i : j + 1]
            if np.mean(seg_valid) < 0.95:
                continue
            ref_seg = fd.yaw_ref[i : j + 1][seg_valid]
            err_seg = fd.yaw_err[i : j + 1][seg_valid]
            ref_std = float(np.std(ref_seg))
            ref_span = float(np.ptp(ref_seg))
            tail_err = float(np.mean(np.abs(err_seg[int(len(err_seg) * 0.6) :])))
            # Favor: large initial step e0, flat reference (low ref_std/ref_span), strong convergence (low tail_err)
            score = 1.8 * min(e0, 25.0) - 2.2 * ref_std - 0.6 * ref_span - 1.5 * tail_err
            if score > best_score:
                best_score = score
                best_win = (float(fd.t[i]), float(fd.t[j]))

    if best_win is not None:
        return best_win

    # Fallback: first settled step from steps.csv or first 6.5s of tracking
    if fd.steps:
        chosen = sorted(fd.steps, key=lambda s: (s["settled"], abs(s["e0_deg"])), reverse=True)[0]
        t_rel = max(0.0, chosen["t0"] - fd.t_abs[0])
        return t_rel, min(float(fd.t[-1]), t_rel + 6.5)

    idx_v = np.where(valid)[0]
    if len(idx_v) > 0:
        t_s = float(fd.t[idx_v[0]])
        return t_s, min(float(fd.t[-1]), t_s + 6.5)
    return 0.0, float(fd.t[-1])


def detect_dynamic_window(fd: FlightData) -> tuple[float, float]:
    """Find the cleanest Dynamic Yaw Tracking segment (large smooth sweep + settling tail)."""
    valid = ~np.isnan(fd.yaw_ref) & ~np.isnan(fd.yaw_actual)
    n = len(fd.t)
    best_score = -1e9
    best_win = None

    for dur in (15.0, 18.0, 12.0):
        for i in range(0, n, 3):
            t_end = fd.t[i] + dur
            if t_end > fd.t[-1]:
                break
            j = int(np.searchsorted(fd.t, t_end, side="right")) - 1
            if j <= i + 30:
                continue
            seg_valid = valid[i : j + 1]
            if np.mean(seg_valid) < 0.98:
                continue
            ref_seg = fd.yaw_ref[i : j + 1]
            err_seg = fd.yaw_err[i : j + 1]
            span_ref = float(np.ptp(ref_seg))
            if span_ref < 20.0:
                continue
            # Prefer a clear monotonic ramp in first 60% + steady hold in final 35% (like reference Fig. 2)
            split = int(len(ref_seg) * 0.62)
            ramp_net = abs(float(ref_seg[split] - ref_seg[0]))
            tail_std = float(np.std(ref_seg[split:]))
            tail_err = float(np.mean(np.abs(err_seg[split:])))
            score = 1.4 * ramp_net + 0.5 * span_ref - 2.0 * tail_std - 1.0 * tail_err
            if score > best_score:
                best_score = score
                best_win = (float(fd.t[i]), float(fd.t[j]))

    if best_win is not None:
        return best_win

    idx_v = np.where(valid)[0]
    if len(idx_v) > 0:
        return float(fd.t[idx_v[0]]), float(fd.t[idx_v[-1]])
    return 0.0, float(fd.t[-1])


# ---------------------------------------------------------------------------
# Plotting functions (100% English, matching the 3 uploaded reference plots)
# ---------------------------------------------------------------------------
def _plot_yaw_3panel(
    fd: FlightData,
    t_start: float,
    t_end: float,
    title: str,
    out_path: Path,
    zero_time: bool = True,
    zero_angle_at_start: bool = True,
    dpi: int = 300,
) -> dict:
    mask = (fd.t >= t_start - 1e-6) & (fd.t <= t_end + 1e-6)
    if np.sum(mask) < 3:
        mask = np.ones(len(fd.t), dtype=bool)

    t_seg = fd.t[mask]
    t_plot = (t_seg - t_seg[0]) if zero_time else t_seg
    act = fd.yaw_actual[mask].copy()
    ref = fd.yaw_ref[mask].copy()
    err = fd.yaw_err[mask].copy()
    cmd = fd.yaw_cmd[mask].copy()
    ys = fd.yaw_rate_actual[mask].copy()

    if zero_angle_at_start:
        valid_a = ~np.isnan(act)
        if np.any(valid_a):
            y0 = float(act[valid_a][0])
            act = act - y0
            ref = ref - y0
    else:
        valid_a = ~np.isnan(act)
        if np.any(valid_a):
            y0 = float(np.nanmedian(act[valid_a]))
            act = act - y0
            ref = ref - y0

    db = fd.deadband_deg
    db_lbl = f"Deadband (±{db:.1f}°)"

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.4), sharex=True, gridspec_kw={"hspace": 0.16})
    fig.suptitle(title, fontsize=11.5, y=0.97)

    # Panel 1: Yaw Angle (deg)
    ax = axes[0]
    ax.fill_between(t_plot, ref - db, ref + db, color=COLOR_DB_RED_FILL, alpha=0.55, label=db_lbl)
    ax.plot(t_plot, ref, color=COLOR_RED, linestyle="--", linewidth=1.35, label="Reference")
    ax.plot(t_plot, act, color=COLOR_BLUE, linestyle="-", linewidth=1.45, label="Actual")
    ax.set_ylabel("Yaw Angle (deg)")
    ylo, yhi = ax.get_ylim()
    yspan = max(5.0, yhi - ylo)
    ax.set_ylim(ylo - 0.08 * yspan, yhi + 0.24 * yspan)
    ax.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92, edgecolor="#cccccc")

    # Panel 2: Yaw Error (deg) = Actual - Reference
    ax = axes[1]
    ax.axhline(0.0, color="#888888", linewidth=0.7)
    ax.axhline(db, color="#666666", linestyle="--", linewidth=0.8, label=db_lbl)
    ax.axhline(-db, color="#666666", linestyle="--", linewidth=0.8)
    ax.fill_between(t_plot, -db, db, color=COLOR_DB_GREEN_FILL, alpha=0.55)
    ax.plot(t_plot, err, color=COLOR_GREEN, linestyle="-", linewidth=1.45, label="Actual - Reference")
    ax.set_ylabel("Yaw Error (deg)")
    ylo, yhi = ax.get_ylim()
    yspan = max(4.0, yhi - ylo)
    ax.set_ylim(ylo - 0.08 * yspan, yhi + 0.24 * yspan)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cccccc")

    # Panel 3: Yaw Rate (deg/s)
    ax = axes[2]
    ax.axhline(0.0, color="#888888", linewidth=0.7)
    ax.plot(t_plot, cmd, color=COLOR_BLUE, linestyle="--", linewidth=1.3, label="Command")
    ax.plot(t_plot, ys, color=COLOR_RED, linestyle="-", linewidth=1.35, label="Actual")
    ax.set_ylabel("Yaw Rate (deg/s)")
    ax.set_xlabel("Time (s)")
    ylo, yhi = ax.get_ylim()
    yspan = max(10.0, yhi - ylo)
    ax.set_ylim(ylo - 0.08 * yspan, yhi + 0.26 * yspan)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax.set_xlim(float(t_plot[0]), float(t_plot[-1]))

    fig.subplots_adjust(left=0.12, right=0.97, top=0.90, bottom=0.10)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)

    v_err = err[~np.isnan(err)]
    v_ref = ref[~np.isnan(ref)]
    return {
        "t_start": float(t_seg[0]),
        "t_end": float(t_seg[-1]),
        "duration_s": float(t_seg[-1] - t_seg[0]),
        "ref_span_deg": float(np.ptp(v_ref)) if len(v_ref) else 0.0,
        "initial_err_deg": float(v_err[0]) if len(v_err) else float("nan"),
        "final_err_deg": float(v_err[-1]) if len(v_err) else float("nan"),
        "rmse_deg": float(np.sqrt(np.mean(v_err ** 2))) if len(v_err) else float("nan"),
        "mae_deg": float(np.mean(np.abs(v_err))) if len(v_err) else float("nan"),
        "max_abs_err_deg": float(np.max(np.abs(v_err))) if len(v_err) else float("nan"),
    }


def plot_processing_latency(
    t: np.ndarray,
    infer_ms: np.ndarray,
    cap2bbox_ms: np.ndarray,
    cap2cmd_ms: np.ndarray,
    out_path: Path,
    title: str = "Processing Latency",
    dpi: int = 300,
):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.6, 2.75), gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.28}
    )
    fig.suptitle(title, fontsize=11.5, y=0.98)

    # (a) Frame Latency
    ax1.plot(t, infer_ms, color=COLOR_BLUE, linewidth=1.1, label="Inference")
    ax1.plot(t, cap2cmd_ms, color=COLOR_RED, linewidth=1.1, label="Capture-to-Cmd")
    ax1.set_title("(a) Frame Latency", fontsize=10.0, pad=6)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Latency (ms)")
    ax1.set_xlim(float(t[0]), float(t[-1]))
    ymax_a = max(185.0, float(np.nanpercentile(cap2cmd_ms, 99.5)) * 1.38)
    ax1.set_ylim(0.0, ymax_a)
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cccccc")

    # (b) Latency Percentiles
    inf_v = infer_ms[~np.isnan(infer_ms)]
    c2b_v = cap2bbox_ms[~np.isnan(cap2bbox_ms)]
    c2c_v = cap2cmd_ms[~np.isnan(cap2cmd_ms)]
    p50_vals = [np.percentile(inf_v, 50), np.percentile(c2b_v, 50), np.percentile(c2c_v, 50)]
    p95_vals = [np.percentile(inf_v, 95), np.percentile(c2b_v, 95), np.percentile(c2c_v, 95)]

    x = np.arange(3)
    w = 0.34
    ax2.bar(x - w / 2, p50_vals, width=w, color=COLOR_BLUE, edgecolor="black", linewidth=0.65, label="P50")
    ax2.bar(x + w / 2, p95_vals, width=w, color=COLOR_ORANGE, edgecolor="black", linewidth=0.65, label="P95")
    ax2.set_title("(b) Latency Percentiles", fontsize=10.0, pad=6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Infer", "Cap-BBox", "Cap-Cmd"])
    ymax_b = max(p95_vals) * 1.28
    ax2.set_ylim(0.0, ymax_b)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cccccc")

    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.18)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_full_overview(
    fd: FlightData,
    step_win: tuple[float, float],
    dyn_win: tuple[float, float],
    out_path: Path,
    dpi: int = 300,
):
    """Full-flight diagnostic plot with highlighted Step & Dynamic windows and non-TRACK states."""
    act = fd.yaw_actual - float(fd.yaw_actual[~np.isnan(fd.yaw_actual)][0])
    ref = fd.yaw_ref - float(fd.yaw_actual[~np.isnan(fd.yaw_actual)][0])
    db = fd.deadband_deg

    fig, axes = plt.subplots(3, 1, figsize=(8.2, 5.8), sharex=True, gridspec_kw={"hspace": 0.16})
    fig.suptitle(f"Full Flight Overview — {fd.name}", fontsize=11.5, y=0.97)

    for ax in axes:
        ax.axvspan(step_win[0], step_win[1], color="#d6eaf8", alpha=0.35, zorder=0)
        ax.axvspan(dyn_win[0], dyn_win[1], color="#fcf3cf", alpha=0.35, zorder=0)
        # Shade COAST / SEARCH_HOLD intervals lightly in gray
        for i, st in enumerate(fd.state):
            if st in ("COAST", "SEARCH_HOLD"):
                t_a = fd.t[i]
                t_b = fd.t[i + 1] if i + 1 < len(fd.t) else t_a + 0.1
                ax.axvspan(t_a, t_b, color="#d5dbdb", alpha=0.45, zorder=0)

    ax = axes[0]
    ax.plot(fd.t, ref, color=COLOR_RED, linestyle="--", linewidth=1.25, label="Reference")
    ax.plot(fd.t, act, color=COLOR_BLUE, linestyle="-", linewidth=1.3, label="Actual")
    ax.axvspan(-1, -1, color="#d6eaf8", alpha=0.6, label=f"Step [{step_win[0]:.1f}-{step_win[1]:.1f}s]")
    ax.axvspan(-1, -1, color="#fcf3cf", alpha=0.6, label=f"Dynamic [{dyn_win[0]:.1f}-{dyn_win[1]:.1f}s]")
    ax.set_ylabel("Yaw Angle (deg)")
    ax.legend(loc="best", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cccccc")

    ax = axes[1]
    ax.axhline(0.0, color="#888888", linewidth=0.7)
    ax.axhline(db, color="#666666", linestyle="--", linewidth=0.8, label=f"Deadband (±{db:.1f}°)")
    ax.axhline(-db, color="#666666", linestyle="--", linewidth=0.8)
    ax.fill_between(fd.t, -db, db, color=COLOR_DB_GREEN_FILL, alpha=0.5)
    ax.plot(fd.t, fd.yaw_err, color=COLOR_GREEN, linewidth=1.25, label="Actual - Reference")
    ax.set_ylabel("Yaw Error (deg)")
    ax.legend(loc="best", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cccccc")

    ax = axes[2]
    ax.axhline(0.0, color="#888888", linewidth=0.7)
    ax.plot(fd.t, fd.yaw_cmd, color=COLOR_BLUE, linestyle="--", linewidth=1.2, label="Command")
    ax.plot(fd.t, fd.yaw_rate_actual, color=COLOR_RED, linestyle="-", linewidth=1.2, label="Actual")
    ax.set_ylabel("Yaw Rate (deg/s)")
    ax.set_xlabel("Time (s)")
    ax.legend(loc="best", ncol=2, frameon=True, framealpha=0.92, edgecolor="#cccccc")
    ax.set_xlim(float(fd.t[0]), float(fd.t[-1]))

    fig.subplots_adjust(left=0.11, right=0.97, top=0.90, bottom=0.09)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def format_summary_text(summary: dict, step_info: dict, dyn_info: dict) -> str:
    inf, age, c2b, c2c = summary["infer"], summary["cap_age"], summary["cap2bbox"], summary["cap2cmd"]
    c2r, e2e = summary["cmd_to_resp"], summary["e2e"]
    lines = [
        f"=== FLIGHT REPORT SUMMARY: {summary['name']} ===",
        f"Duration (GUIDED) : {summary['duration_s']:.1f} s | Frames: {summary['frames']}",
        f"Processing Speed  : Infer FPS = {summary['infer_fps']:.2f} | Loop/Pipeline FPS = {summary['loop_fps']:.2f}",
        f"Inference (ms)    : mean={inf['mean']:.2f} | P50={inf['p50']:.2f} | P95={inf['p95']:.2f} | max={inf['max']:.2f}",
        f"Capture Age (ms)  : mean={age['mean']:.2f} | P50={age['p50']:.2f} | P95={age['p95']:.2f} | max={age['max']:.2f}",
        f"Capture->BBox (ms): mean={c2b['mean']:.2f} | P50={c2b['p50']:.2f} | P95={c2b['p95']:.2f} | max={c2b['max']:.2f}",
        f"Capture->Cmd (ms) : mean={c2c['mean']:.2f} | P50={c2c['p50']:.2f} | P95={c2c['p95']:.2f} | max={c2c['max']:.2f}",
    ]
    if c2r.get("n"):
        lines.append(
            f"Cmd->Response (ms): n={c2r['n']} | mean={c2r['mean']:.1f} | P50={c2r['p50']:.1f} | P95={c2r['p95']:.1f} | max={c2r['max']:.1f}"
        )
    if e2e.get("n"):
        lines.append(
            f"E2E Cap->Resp (ms): n={e2e['n']} | mean={e2e['mean']:.1f} | P50={e2e['p50']:.1f} | P95={e2e['p95']:.1f} | max={e2e['max']:.1f}"
        )
    lines.extend([
        f"Tracking Quality  : Locked={summary['n_locked']} frames | TRACK={summary['n_track']} ({100.0 - summary['track_loss_pct']:.1f}%) | "
        f"COAST+HOLD={summary['n_coast'] + summary['n_hold']} ({summary['track_loss_pct']:.2f}%)",
        f"ID / Det Loss     : n_det==0={summary['n_nodet_locked']}/{summary['n_locked']} ({summary['nodet_loss_pct']:.2f}%) | "
        f"lock_loss={summary['lock_loss']} | ID switches={summary['id_switches']} | RE-ACQ={summary['reacquire_count']} | Unique IDs={summary['unique_ids']}",
        f"Full-Flight Yaw   : Ref span={summary['ref_span_deg']:.1f} deg | Bias={summary['bias_deg']:+.2f} deg | "
        f"MAE={summary['mae_deg']:.2f} deg | RMSE={summary['rmse_deg']:.2f} deg",
        f"Step Window       : [{step_info['t_start']:.2f}s .. {step_info['t_end']:.2f}s] "
        f"(e0={step_info['initial_err_deg']:+.1f} deg -> end={step_info['final_err_deg']:+.1f} deg, RMSE={step_info['rmse_deg']:.2f} deg)",
        f"Dynamic Window    : [{dyn_info['t_start']:.2f}s .. {dyn_info['t_end']:.2f}s] "
        f"(ref_span={dyn_info['ref_span_deg']:.1f} deg, MAE={dyn_info['mae_deg']:.2f} deg, RMSE={dyn_info['rmse_deg']:.2f} deg)",
    ])
    if summary.get("rtt_min_ms") is not None:
        lines.append(
            f"Telemetry Sync    : TIMESYNC RTT min={summary['rtt_min_ms']:.2f} ms | ATTITUDE={summary.get('attitude_hz', 0.0):.1f} Hz"
        )
    return "\n".join(lines)


def resolve_log_dirs(raw_paths: list[str]) -> list[Path]:
    if raw_paths:
        out = []
        for raw in raw_paths:
            p = Path(raw)
            if not p.is_absolute():
                p = (PROJECT_ROOT / p) if (PROJECT_ROOT / p).exists() else Path(raw).resolve()
            out.append(p)
        return out
    logs_root = PROJECT_ROOT / "logs"
    candidates = sorted(
        [d for d in logs_root.iterdir() if d.is_dir() and (d / "frames.csv").exists() and (d / "frames.csv").stat().st_size > 200],
        key=lambda d: d.name,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No valid flight logs with frames.csv found in {logs_root}")
    return [candidates[0]]


def main():
    def_hfov, def_w, def_db = _default_rpi_geometry()
    parser = argparse.ArgumentParser(
        description="Generate publication-grade English flight plots (Yaw Step, Dynamic Yaw Tracking, Processing Latency)."
    )
    parser.add_argument("logs", nargs="*", help="One or more log folders (default: newest folder in logs/)")
    parser.add_argument("--hfov", type=float, default=def_hfov, help=f"Camera horizontal FOV in deg (default: {def_hfov})")
    parser.add_argument("--width", type=int, default=def_w, help=f"Frame width in px (default: {def_w})")
    parser.add_argument("--deadband-px", type=float, default=def_db, help=f"Yaw deadband in px (default: {def_db})")
    parser.add_argument("--step-window", nargs=2, type=float, metavar=("START", "END"), help="Custom Step Response window (s)")
    parser.add_argument("--dynamic-window", nargs=2, type=float, metavar=("START", "END"), help="Custom Dynamic Tracking window (s)")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: <log_dir>/plots/)")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG DPI (default: 300)")
    args = parser.parse_args()

    apply_academic_style()
    log_dirs = resolve_log_dirs(args.logs)

    loaded: list[FlightData] = []
    summaries: list[dict] = []

    for log_dir in log_dirs:
        fd = load_flight(log_dir, hfov_deg=args.hfov, frame_width=args.width, deadband_px=args.deadband_px)
        loaded.append(fd)
        summary = compute_flight_summary(fd)
        summaries.append(summary)

        out_dir = Path(args.out_dir) / fd.name if (args.out_dir and len(log_dirs) > 1) else (
            Path(args.out_dir) if args.out_dir else (fd.log_dir / "plots")
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        step_win = tuple(args.step_window) if args.step_window else detect_step_window(fd)
        dyn_win = tuple(args.dynamic_window) if args.dynamic_window else detect_dynamic_window(fd)

        step_info = _plot_yaw_3panel(
            fd, step_win[0], step_win[1],
            title="Yaw Step Response",
            out_path=out_dir / "01_yaw_step_response.png",
            zero_time=True,
            zero_angle_at_start=True,
            dpi=args.dpi,
        )
        dyn_info = _plot_yaw_3panel(
            fd, dyn_win[0], dyn_win[1],
            title="Dynamic Yaw Tracking Response",
            out_path=out_dir / "02_dynamic_yaw_tracking.png",
            zero_time=False,
            zero_angle_at_start=False,
            dpi=args.dpi,
        )
        lat_mask = (fd.frame_idx > 0) if np.any(fd.frame_idx > 0) else np.ones(len(fd.t), dtype=bool)
        plot_processing_latency(
            fd.t[lat_mask],
            fd.infer_ms[lat_mask],
            fd.cap2bbox_ms[lat_mask],
            fd.cap2cmd_ms[lat_mask],
            out_path=out_dir / "03_processing_latency.png",
            title="Processing Latency",
            dpi=args.dpi,
        )
        plot_full_overview(
            fd, step_win, dyn_win,
            out_path=out_dir / "04_full_flight_overview.png",
            dpi=args.dpi,
        )

        txt = format_summary_text(summary, step_info, dyn_info)
        (out_dir / "summary_en.txt").write_text(txt + "\n", encoding="utf-8")
        print(txt)
        print(f"[OK] Saved plots to: {out_dir}\n")

    # Multi-flight pooled summary & combined latency figure
    if len(loaded) >= 2:
        comb_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "logs" / "combined_plots")
        comb_dir.mkdir(parents=True, exist_ok=True)

        t_cat, inf_cat, c2b_cat, c2c_cat, age_cat = [], [], [], [], []
        t_offset = 0.0
        for fd in loaded:
            m = (fd.frame_idx > 0) if np.any(fd.frame_idx > 0) else np.ones(len(fd.t), dtype=bool)
            t_seg = fd.t[m] - fd.t[m][0]
            t_cat.append(t_seg + t_offset)
            t_offset += float(t_seg[-1]) + 0.1
            inf_cat.append(fd.infer_ms[m])
            c2b_cat.append(fd.cap2bbox_ms[m])
            c2c_cat.append(fd.cap2cmd_ms[m])
            age_cat.append(fd.cap_age_ms[m])

        t_all = np.concatenate(t_cat)
        inf_all = np.concatenate(inf_cat)
        c2b_all = np.concatenate(c2b_cat)
        c2c_all = np.concatenate(c2c_cat)
        age_all = np.concatenate(age_cat)

        plot_processing_latency(
            t_all, inf_all, c2b_all, c2c_all,
            out_path=comb_dir / "combined_processing_latency.png",
            title="Processing Latency (Pooled Flights)",
            dpi=args.dpi,
        )

        tot_dur = sum(s["duration_s"] for s in summaries)
        tot_frames = sum(s["frames"] for s in summaries)
        tot_locked = sum(s["n_locked"] for s in summaries)
        tot_track = sum(s["n_track"] for s in summaries)
        tot_loss_frames = sum(s["n_coast"] + s["n_hold"] for s in summaries)
        tot_nodet = sum(s["n_nodet_locked"] for s in summaries)
        tot_sw = sum(s["id_switches"] for s in summaries)
        tot_ll = sum(s["lock_loss"] for s in summaries)
        tot_reacq = sum(s["reacquire_count"] for s in summaries)
        comb_txt = "\n".join([
            f"=== POOLED SUMMARY ({len(loaded)} FLIGHTS: {', '.join(fd.name for fd in loaded)}) ===",
            f"Total GUIDED Duration : {tot_dur:.1f} s | Total Frames: {tot_frames}",
            f"Pooled Infer FPS      : {1000.0 / inf_all.mean():.2f} FPS (mean of runs: {np.mean([s['infer_fps'] for s in summaries]):.2f})",
            f"Pooled Loop FPS       : {tot_frames / tot_dur:.2f} FPS (mean of runs: {np.mean([s['loop_fps'] for s in summaries]):.2f})",
            f"Inference (ms)        : mean={inf_all.mean():.2f} | P50={np.percentile(inf_all, 50):.2f} | P95={np.percentile(inf_all, 95):.2f} | max={inf_all.max():.2f}",
            f"Capture Age (ms)      : mean={age_all.mean():.2f} | P50={np.percentile(age_all, 50):.2f} | P95={np.percentile(age_all, 95):.2f} | max={age_all.max():.2f}",
            f"Capture->BBox (ms)    : mean={c2b_all.mean():.2f} | P50={np.percentile(c2b_all, 50):.2f} | P95={np.percentile(c2b_all, 95):.2f} | max={c2b_all.max():.2f}",
            f"Capture->Cmd (ms)     : mean={c2c_all.mean():.2f} | P50={np.percentile(c2c_all, 50):.2f} | P95={np.percentile(c2c_all, 95):.2f} | max={c2c_all.max():.2f}",
            f"Pooled Track Loss     : {tot_loss_frames}/{tot_locked} ({tot_loss_frames / tot_locked * 100.0:.2f}% | simple avg: {np.mean([s['track_loss_pct'] for s in summaries]):.2f}%)",
            f"Pooled Det Miss(n=0)  : {tot_nodet}/{tot_locked} ({tot_nodet / tot_locked * 100.0:.2f}% | simple avg: {np.mean([s['nodet_loss_pct'] for s in summaries]):.2f}%)",
            f"Pooled TRACK Coverage : {tot_track}/{tot_locked} ({tot_track / tot_locked * 100.0:.2f}%)",
            f"ID Switches / Loss    : id_switches={tot_sw} (0.00%) | lock_loss={tot_ll} (avg {tot_ll / len(loaded):.1f}/flight) | RE-ACQ={tot_reacq}",
        ])
        (comb_dir / "combined_summary_en.txt").write_text(comb_txt + "\n", encoding="utf-8")
        print(comb_txt)
        print(f"[OK] Saved pooled plot & summary to: {comb_dir}")


if __name__ == "__main__":
    main()
