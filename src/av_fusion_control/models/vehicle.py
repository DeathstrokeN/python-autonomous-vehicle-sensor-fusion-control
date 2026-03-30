from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np

def load_config(path="configs/default.json"):
    return json.loads(Path(path).read_text())

def wrap_to_pi(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi

class VehicleModel:
    def __init__(self, cfg):
        self.dt = cfg["dt"]
        self.Lf = cfg["Lf"]
        self.Lr = cfg["Lr"]
        self.L = self.Lf + self.Lr
        self.delta_max = math.radians(cfg["delta_max_deg"])
        self.a_max = cfg["a_max"]

    def dynamics(self, x, u):
        X, Y, psi, v = x
        delta, a = u
        beta = math.atan((self.Lr / self.L) * math.tan(delta))
        Xdot = v * math.cos(psi + beta)
        Ydot = v * math.sin(psi + beta)
        psidot = (v / self.Lr) * math.sin(beta)
        vdot = a
        return np.array([Xdot, Ydot, psidot, vdot], dtype=float)

    def step(self, x, u, w=None):
        dt = self.dt
        f = lambda s: self.dynamics(s, u)
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x_next = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        if w is not None:
            x_next = x_next + w
        x_next[2] = wrap_to_pi(x_next[2])
        return x_next

    def measurement(self, x, u):
        psi = x[2]
        v = x[3]
        delta = u[0]
        beta = math.atan((self.Lr / self.L) * math.tan(delta))
        r = (v / self.Lr) * math.sin(beta)
        return np.array([x[0], x[1], psi, v, r], dtype=float)

def reference_path(t, cfg):
    v_ref = cfg["v_ref"]
    Xr = v_ref * t
    Yr = 2.0 * np.sin(0.08 * Xr) + 0.6 * np.sin(0.22 * Xr)
    dYr_dX = 2.0 * 0.08 * np.cos(0.08 * Xr) + 0.6 * 0.22 * np.cos(0.22 * Xr)
    psir = np.arctan(dYr_dX)
    return np.array([Xr, Yr, psir, v_ref], dtype=float)
