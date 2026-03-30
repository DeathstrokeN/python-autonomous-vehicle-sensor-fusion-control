# Python Autonomous Vehicle Control with Sensor Fusion

A complete Python project for **autonomous vehicle trajectory tracking** using:

- a **nonlinear kinematic bicycle model**
- **multi-sensor data fusion**
- an **Extended Kalman Filter (EKF)**
- a **Sliding Mode Controller (SMC)** for robust path tracking
- CSV-based sensor data generation, reading, and processing

This repository is built as a meaningful perception-control pipeline rather than a toy script.

## Why this project is relevant

In autonomous driving, control performance depends strongly on the quality of the estimated state.  
That is why this repository combines:

1. **sensor simulation and logging**
2. **data fusion**
3. **nonlinear robust control**

The pipeline is:

- simulate a reference-driving scenario
- generate noisy sensor data and save them as CSV
- re-read the CSV
- estimate the vehicle state with an EKF
- control the vehicle with SMC
- analyze tracking and estimation performance

## Model

The vehicle is described by a nonlinear kinematic bicycle model with state:

```text
x = [X, Y, psi, v]
```

and input:

```text
u = [delta, a]
```

where:
- `X, Y` are global coordinates
- `psi` is yaw
- `v` is longitudinal speed
- `delta` is steering
- `a` is longitudinal acceleration

## Sensors

The generated CSV contains:
- GPS position: `X_gps`, `Y_gps`
- yaw measurement: `psi_meas`
- wheel-speed measurement: `v_meas`
- yaw-rate measurement: `r_meas`

## Estimation

The EKF fuses these measurements with the nonlinear process model to provide a cleaner estimate than raw sensor streams.

## Control

The lateral controller is a **Sliding Mode Controller** based on:
- lateral deviation
- heading error
- a sliding surface

The longitudinal command is a simple speed regulation term.

## Repository structure

```bash
python_autonomous_vehicle_sensor_fusion_control/
├── README.md
├── requirements.txt
├── configs/default.json
├── scripts/
│   ├── generate_sensor_csv.py
│   ├── run_pipeline.py
│   └── generate_demo_results.py
├── src/av_fusion_control/
│   ├── models/vehicle.py
│   ├── fusion/ekf.py
│   ├── control/smc_controller.py
│   └── utils/plotting.py
├── data/
├── results/
└── docs/
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Generate synthetic sensor logs:

```bash
python scripts/generate_sensor_csv.py
```

Run estimation + control + plots:

```bash
python scripts/run_pipeline.py
```

## Included outputs

This repository already includes:
- path tracking figure
- EKF estimation error figure
- control input figure
- tracking error figure
- metrics JSON

Important note:
the bundled figures are illustrative outputs generated in this environment so the repository is immediately presentable on GitHub.
The full Python pipeline is included so you can regenerate everything locally.

## Example bundled metrics

- tracking RMSE: **0.161 m**
- maximum tracking error: **0.328 m**
- mean absolute yaw estimation error: **0.0036 rad**
- mean absolute speed estimation error: **0.0151 m/s**
