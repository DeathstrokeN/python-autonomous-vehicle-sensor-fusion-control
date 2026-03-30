from __future__ import annotations
import math
import numpy as np
from src.av_fusion_control.models.vehicle import wrap_to_pi

class SMCController:
    def __init__(self, cfg):
        self.lambda_e = cfg["lambda_e"]
        self.k_s = cfg["k_s"]
        self.k_psi = cfg["k_psi"]
        self.k_v = cfg["k_v"]
        self.delta_max = math.radians(cfg["delta_max_deg"])
        self.a_max = cfg["a_max"]

    def act(self, x_hat, x_ref):
        X, Y, psi, v = x_hat
        Xr, Yr, psir, vr = x_ref

        ex = X - Xr
        ey = Y - Yr
        e_lat = -math.sin(psir) * ex + math.cos(psir) * ey
        e_psi = wrap_to_pi(psi - psir)

        s = self.lambda_e * e_lat + e_psi
        delta = -self.k_psi * e_psi - self.k_s * np.tanh(4.0 * s)
        delta = float(np.clip(delta, -self.delta_max, self.delta_max))

        a = self.k_v * (vr - v)
        a = float(np.clip(a, -self.a_max, self.a_max))
        return np.array([delta, a], dtype=float)
