# Methodology

## Model
Nonlinear kinematic bicycle model for path tracking at moderate speed.

## Fusion
Extended Kalman Filter using GPS position, yaw, speed, and yaw-rate related data.

## Control
Sliding Mode Control for robust nonlinear path tracking.

## Data workflow
The repository explicitly generates CSV logs and then reuses them in the estimation/control pipeline.
