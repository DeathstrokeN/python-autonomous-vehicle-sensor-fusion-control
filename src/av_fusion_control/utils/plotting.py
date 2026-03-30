from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

def save_metrics(metrics, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

def plot_results(t, x_true, x_hat, ref, u_log, gps_xy, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    track_err = np.sqrt((x_true[:,0] - ref[:,0])**2 + (x_true[:,1] - ref[:,1])**2)
    e_est = x_true - x_hat

    plt.figure(figsize=(8,6))
    plt.plot(ref[:,0], ref[:,1], "--", linewidth=1.5, label="Reference path")
    plt.plot(x_true[:,0], x_true[:,1], linewidth=2.0, label="True path")
    plt.plot(x_hat[:,0], x_hat[:,1], ":", linewidth=1.5, label="EKF estimate")
    plt.scatter(gps_xy[::10,0], gps_xy[::10,1], s=8, alpha=0.35, label="GPS")
    plt.axis("equal")
    plt.grid(True)
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.title("Reference vs true vs EKF-estimated path")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "path_tracking.png", dpi=180)
    plt.close()

    fig, axs = plt.subplots(2,1, figsize=(8,6), sharex=True)
    axs[0].plot(t, e_est[:,0], label="e_X")
    axs[0].plot(t, e_est[:,1], label="e_Y")
    axs[0].grid(True)
    axs[0].set_ylabel("Position estimation error [m]")
    axs[0].legend()
    axs[1].plot(t, e_est[:,2], label="e_psi")
    axs[1].plot(t, e_est[:,3], label="e_v")
    axs[1].grid(True)
    axs[1].set_ylabel("State estimation error")
    axs[1].set_xlabel("Time [s]")
    axs[1].legend()
    plt.suptitle("EKF estimation errors")
    plt.tight_layout()
    plt.savefig(out_dir / "estimation_errors.png", dpi=180)
    plt.close()

    fig, axs = plt.subplots(2,1, figsize=(8,6), sharex=True)
    axs[0].plot(t[:-1], u_log[:,0])
    axs[0].grid(True)
    axs[0].set_ylabel("delta [rad]")
    axs[0].set_title("Steering command")
    axs[1].plot(t[:-1], u_log[:,1])
    axs[1].grid(True)
    axs[1].set_ylabel("a [m/s²]")
    axs[1].set_xlabel("Time [s]")
    axs[1].set_title("Acceleration command")
    plt.tight_layout()
    plt.savefig(out_dir / "control_inputs.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8,4))
    plt.plot(t, track_err)
    plt.grid(True)
    plt.xlabel("Time [s]")
    plt.ylabel("Tracking error [m]")
    plt.title("Global tracking error")
    plt.tight_layout()
    plt.savefig(out_dir / "tracking_error.png", dpi=180)
    plt.close()

    metrics = {
        "tracking_rmse_m": float(np.sqrt(np.mean(track_err**2))),
        "max_tracking_error_m": float(np.max(track_err)),
        "mean_abs_yaw_est_error_rad": float(np.mean(np.abs(e_est[:,2]))),
        "mean_abs_speed_est_error_mps": float(np.mean(np.abs(e_est[:,3]))),
    }
    save_metrics(metrics, out_dir / "metrics.json")
    return metrics
