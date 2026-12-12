
# Cessna 172 3-DOF Flight Simulation

A 3-DOF longitudinal flight simulation of the Cessna 172, written in Python.
I worked the equations out by hand first, then wrote the code and checked that it
reproduces the hand calculation.

## What it does

- Reads CL, CD and Cm versus angle of attack (-180° to +180°)
- Computes lift, drag and pitching moment
- Integrates u, w, q, theta, x and h with explicit Euler
- Plots the results live

## How to run

```
pip install numpy pandas matplotlib scipy
python check_step.py      # one time step, compare with hand_calc/
python simulate_live.py   # live simulation, close the window to stop
```

## Folders

- `data/` aerodynamic data
- `hand_calc/` hand calculation photos
- `*.py` simulation code

## Status

Work in progress. The model has no elevator or pitch damping yet, so the
aircraft settles at the angle where Cm = 0 and dives. This is expected.

## Data credit

"Cessna 172 Flight Simulation Data" by Marek M. Cel (CC0).
