from __future__ import annotations
import pandas as pd
import numpy as np
from src.av_fusion_control.models.vehicle import load_config, VehicleModel, reference_path
from src.av_fusion_control.fusion.ekf import EKF
from src.av_fusion_control.control.smc_controller import SMCController
from src.av_fusion_control.utils.plotting import plot_results

def main():
    cfg = load_config()
    model = VehicleModel(cfg)
    ekf = EKF(model, cfg)
    ctrl = SMCController(cfg)

    df = pd.read_csv("data/sensor_measurements.csv")
    t = df["time"].to_numpy()
    x_true = df[["X_true","Y_true","psi_true","v_true"]].to_numpy()
    Y = df[["X_gps","Y_gps","psi_meas","v_meas","r_meas"]].to_numpy()

    N = len(t)
    x_hat = np.zeros((N, 4))
    ref = np.zeros((N, 4))
    u_log = np.zeros((N - 1, 2))
    x_hat[0] = np.array(cfg["x0_hat"], dtype=float)

    for k in range(N - 1):
        x_ref = reference_path(t[k], cfg)
        ref[k] = x_ref
        u = ctrl.act(x_hat[k], x_ref)
        u_log[k] = u
        x_pred = ekf.predict(x_hat[k], u)
        x_hat[k + 1] = ekf.update(x_pred, Y[k + 1], u)

    ref[-1] = reference_path(t[-1], cfg)
    metrics = plot_results(t, x_true, x_hat, ref, u_log, Y[:, :2], "results")
    print(metrics)

if __name__ == "__main__":
    main()
