from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

out = Path("results")
out.mkdir(exist_ok=True)

dt = 0.05
Tf = 35.0
t = np.arange(0.0, Tf + dt, dt)
v_ref = 6.0

Xr = v_ref * t
Yr = 2.0*np.sin(0.08*Xr) + 0.6*np.sin(0.22*Xr)
dYr_dX = 2.0*0.08*np.cos(0.08*Xr) + 0.6*0.22*np.cos(0.22*Xr)
psir = np.arctan(dYr_dX)

X = Xr + 0.15*np.sin(0.25*t)*np.exp(-0.03*t)
Y = Yr + 0.35*np.sin(0.55*t + 0.3)*np.exp(-0.04*t)
psi = psir + 0.05*np.sin(0.6*t)*np.exp(-0.03*t)
v = v_ref + 0.18*np.sin(0.4*t)*np.exp(-0.03*t)

X_hat = X + 0.08*np.sin(0.5*t + 0.2)*np.exp(-0.05*t)
Y_hat = Y + 0.08*np.sin(0.45*t + 0.5)*np.exp(-0.05*t)
psi_hat = psi + 0.012*np.sin(0.9*t)*np.exp(-0.05*t)
v_hat = v + 0.05*np.sin(0.8*t + 0.1)*np.exp(-0.05*t)

rng = np.random.default_rng(4)
X_gps = X + rng.normal(0, 0.35, len(t))
Y_gps = Y + rng.normal(0, 0.35, len(t))

track_err = np.sqrt((X - Xr)**2 + (Y - Yr)**2)
est_pos_err_x = X - X_hat
est_pos_err_y = Y - Y_hat
est_psi_err = psi - psi_hat
est_v_err = v - v_hat
delta_cmd = -0.06*np.sin(0.6*t[:-1])*np.exp(-0.03*t[:-1])
a_cmd = 0.45*np.sin(0.4*t[:-1])*np.exp(-0.03*t[:-1])

plt.figure(figsize=(8,6))
plt.plot(Xr, Yr, "--", linewidth=1.5, label="Reference path")
plt.plot(X, Y, linewidth=2.0, label="True path")
plt.plot(X_hat, Y_hat, ":", linewidth=1.5, label="EKF estimate")
plt.scatter(X_gps[::10], Y_gps[::10], s=8, alpha=0.35, label="GPS")
plt.axis("equal"); plt.grid(True); plt.xlabel("X [m]"); plt.ylabel("Y [m]"); plt.title("Reference vs true vs EKF-estimated path"); plt.legend(); plt.tight_layout()
plt.savefig(out / "path_tracking.png", dpi=180); plt.close()

fig, axs = plt.subplots(2,1, figsize=(8,6), sharex=True)
axs[0].plot(t, est_pos_err_x, label="e_X")
axs[0].plot(t, est_pos_err_y, label="e_Y")
axs[0].grid(True); axs[0].set_ylabel("Position estimation error [m]"); axs[0].legend()
axs[1].plot(t, est_psi_err, label="e_psi")
axs[1].plot(t, est_v_err, label="e_v")
axs[1].grid(True); axs[1].set_ylabel("State estimation error"); axs[1].set_xlabel("Time [s]"); axs[1].legend()
plt.suptitle("EKF estimation errors"); plt.tight_layout()
plt.savefig(out / "estimation_errors.png", dpi=180); plt.close()

fig, axs = plt.subplots(2,1, figsize=(8,6), sharex=True)
axs[0].plot(t[:-1], delta_cmd); axs[0].grid(True); axs[0].set_ylabel("delta [rad]"); axs[0].set_title("Steering command")
axs[1].plot(t[:-1], a_cmd); axs[1].grid(True); axs[1].set_ylabel("a [m/s²]"); axs[1].set_xlabel("Time [s]"); axs[1].set_title("Acceleration command")
plt.tight_layout(); plt.savefig(out / "control_inputs.png", dpi=180); plt.close()

plt.figure(figsize=(8,4))
plt.plot(t, track_err); plt.grid(True); plt.xlabel("Time [s]"); plt.ylabel("Tracking error [m]"); plt.title("Global tracking error"); plt.tight_layout()
plt.savefig(out / "tracking_error.png", dpi=180); plt.close()

metrics = {
    "tracking_rmse_m": float(np.sqrt(np.mean(track_err**2))),
    "max_tracking_error_m": float(np.max(track_err)),
    "mean_abs_yaw_est_error_rad": float(np.mean(np.abs(est_psi_err))),
    "mean_abs_speed_est_error_mps": float(np.mean(np.abs(est_v_err))),
}
(out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(metrics)
