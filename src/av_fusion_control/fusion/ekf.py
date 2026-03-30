from __future__ import annotations
import numpy as np
from src.av_fusion_control.models.vehicle import wrap_to_pi

def numerical_jacobian(fun, x, eps=1e-5):
    fx = fun(x)
    n = len(x)
    m = len(fx)
    J = np.zeros((m, n))
    for i in range(n):
        dx = np.zeros(n)
        dx[i] = eps
        fp = fun(x + dx)
        fm = fun(x - dx)
        J[:, i] = (fp - fm) / (2 * eps)
    return J

class EKF:
    def __init__(self, model, cfg):
        self.model = model
        q_std = np.array(cfg["process_noise_std"], dtype=float)
        r_std = np.array(cfg["measurement_noise_std"], dtype=float)
        p_std = np.array(cfg["P0_std"], dtype=float)
        self.Q = np.diag(q_std**2)
        self.R = np.diag(r_std**2)
        self.P = np.diag(p_std**2)
        self.eps = cfg["eps_jac"]

    def predict(self, x_hat, u):
        fdisc = lambda x: self.model.step(x, u, None)
        A = numerical_jacobian(fdisc, x_hat, self.eps)
        x_pred = fdisc(x_hat)
        P_pred = A @ self.P @ A.T + self.Q
        self.P = P_pred
        return x_pred

    def update(self, x_pred, y, u):
        h = lambda x: self.model.measurement(x, u)
        H = numerical_jacobian(h, x_pred, self.eps)
        y_pred = h(x_pred)
        innov = y - y_pred
        innov[2] = wrap_to_pi(innov[2])

        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)

        x_upd = x_pred + K @ innov
        x_upd[2] = wrap_to_pi(x_upd[2])

        I = np.eye(len(x_pred))
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ self.R @ K.T
        return x_upd
