from __future__ import annotations
import csv
import numpy as np
from src.av_fusion_control.models.vehicle import load_config, VehicleModel, reference_path
from src.av_fusion_control.control.smc_controller import SMCController

def main():
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])
    model = VehicleModel(cfg)
    ctrl = SMCController(cfg)

    t = np.arange(0.0, cfg["Tf"] + cfg["dt"], cfg["dt"])
    N = len(t)

    x_true = np.zeros((N, 4))
    x_true[0] = np.array(cfg["x0_true"], dtype=float)
    q_std = np.array(cfg["process_noise_std"], dtype=float)
    r_std = np.array(cfg["measurement_noise_std"], dtype=float)

    for k in range(N - 1):
        x_ref = reference_path(t[k], cfg)
        u = ctrl.act(x_true[k], x_ref)
        w = rng.normal(0.0, q_std)
        x_true[k + 1] = model.step(x_true[k], u, w)

    rows = []
    for k in range(N):
        y = model.measurement(x_true[k], np.array([0.0, 0.0])) + rng.normal(0.0, r_std)
        rows.append([t[k], *x_true[k], *y])

    with open("data/sensor_measurements.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time","X_true","Y_true","psi_true","v_true","X_gps","Y_gps","psi_meas","v_meas","r_meas"])
        writer.writerows(rows)

    print("CSV generated at data/sensor_measurements.csv")

if __name__ == "__main__":
    main()
