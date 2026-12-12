"""
Interactive live 3-DOF longitudinal flight simulation: Cessna 172.

The simulation starts in trimmed level flight. Keyboard inputs change the
pitch command and thrust while it runs, and the plots respond immediately.
Close the plot window (or press Ctrl+C in the terminal) to stop.

State vector: [u, w, q, theta, x, h]
"""

from collections import deque
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from aerodynamic_model import load_aero_data
from dynamics import derivatives
from trim import find_trim

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_FILE = "data/cessna_aero_data.txt"

INITIAL_SPEED = 40.0          # airspeed at start (m/s)
INITIAL_ALTITUDE_M = 1000.0   # display only (m)

CM_STEP = 0.01                # pitch command change per key press
CM_LIMIT = 0.30               # maximum pitch command offset from zero
THRUST_STEP_N = 25.0          # thrust change per key press (N)
THRUST_MAX_N = 2300.0         # upper thrust limit (N)

TIME_STEP_S = 0.002
STEPS_PER_FRAME = 25
PLOT_WINDOW_S = 30.0
STOP_AT_GROUND = False


# ---------------------------------------------------------------------------
# Pilot inputs
# ---------------------------------------------------------------------------
@dataclass
class Controls:
    """Current pilot inputs, updated by keyboard events."""

    thrust: float
    cm_offset: float
    trim_thrust: float
    trim_cm_offset: float

    def handle_key(self, event):
        if event.key == "up":
            self.cm_offset += CM_STEP
        elif event.key == "down":
            self.cm_offset -= CM_STEP
        elif event.key == "right":
            self.thrust += THRUST_STEP_N
        elif event.key == "left":
            self.thrust -= THRUST_STEP_N
        elif event.key == "t":
            self.thrust = self.trim_thrust
            self.cm_offset = self.trim_cm_offset

        self.thrust = float(np.clip(self.thrust, 0.0, THRUST_MAX_N))
        self.cm_offset = float(np.clip(self.cm_offset, -CM_LIMIT, CM_LIMIT))


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def initial_state(speed, alpha_deg):
    """Level-flight start: flight path angle = 0, so theta = alpha."""
    alpha = np.radians(alpha_deg)
    return np.array([speed * np.cos(alpha), speed * np.sin(alpha),
                     0.0, alpha, 0.0, 0.0])


def advance(state, time, aero_data, controls):
    """Advance one plot frame using explicit Euler integration."""
    for _ in range(STEPS_PER_FRAME):
        rates = derivatives(state, aero_data, controls.thrust, controls.cm_offset)
        state = state + rates * TIME_STEP_S
        time += TIME_STEP_S
    return state, time


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def create_figure():
    # Disable matplotlib's default shortcuts so they do not clash with controls.
    for key in plt.rcParams:
        if key.startswith("keymap."):
            plt.rcParams[key] = []

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    lines = {
        "u": axes[0, 0].plot([], [], label="u (forward)")[0],
        "w": axes[0, 0].plot([], [], label="w (downward)")[0],
        "theta": axes[0, 1].plot([], [], label="theta (pitch)")[0],
        "alpha": axes[0, 1].plot([], [], label="alpha (AoA)")[0],
        "altitude": axes[1, 0].plot([], [])[0],
        "q": axes[1, 1].plot([], [])[0],
    }

    axes[0, 0].set_ylabel("Velocity (m/s)")
    axes[0, 1].set_ylabel("Angle (deg)")
    axes[1, 0].set_ylabel("Altitude (m)")
    axes[1, 1].set_ylabel("Pitch rate q (rad/s)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[0, 0].legend(loc="upper left")
    axes[0, 1].legend(loc="upper left")
    for axis in axes.flat:
        axis.grid(True)

    fig.text(0.5, 0.01,
             "Up/Down: pitch command    Left/Right: thrust    T: back to trim",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    return fig, axes, lines


def refresh_plots(fig, axes, lines, history, controls):
    time_values = list(history["time"])
    for name, line in lines.items():
        line.set_data(time_values, list(history[name]))
    for axis in axes.flat:
        axis.relim()
        axis.autoscale_view()

    fig.suptitle(
        f"t = {history['time'][-1]:.1f} s | "
        f"altitude = {history['altitude'][-1]:.0f} m | "
        f"alpha = {history['alpha'][-1]:.2f} deg\n"
        f"pitch command (Cm) = {controls.cm_offset:+.3f} | "
        f"thrust = {controls.thrust:.0f} N"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    aero_data = load_aero_data(DATA_FILE)

    alpha_deg, trim_thrust, trim_cm = find_trim(aero_data, INITIAL_SPEED)
    print(f"Trim: alpha = {alpha_deg:.3f} deg, "
          f"thrust = {trim_thrust:.1f} N, Cm offset = {trim_cm:.4f}")

    controls = Controls(thrust=trim_thrust, cm_offset=trim_cm,
                        trim_thrust=trim_thrust, trim_cm_offset=trim_cm)
    state = initial_state(INITIAL_SPEED, alpha_deg)
    time = 0.0

    max_points = int(PLOT_WINDOW_S / (TIME_STEP_S * STEPS_PER_FRAME)) + 1
    history = {name: deque(maxlen=max_points)
               for name in ("time", "u", "w", "theta", "alpha", "altitude", "q")}

    plt.ion()
    fig, axes, lines = create_figure()
    fig.canvas.mpl_connect("key_press_event", controls.handle_key)

    try:
        while plt.fignum_exists(fig.number):
            state, time = advance(state, time, aero_data, controls)

            u, w, q, theta, _, h = state
            altitude = INITIAL_ALTITUDE_M + h

            history["time"].append(time)
            history["u"].append(u)
            history["w"].append(w)
            history["theta"].append(np.degrees(theta))
            history["alpha"].append(np.degrees(np.arctan2(w, u)))
            history["altitude"].append(altitude)
            history["q"].append(q)

            refresh_plots(fig, axes, lines, history, controls)

            if STOP_AT_GROUND and altitude <= 0.0:
                print(f"Ground contact at t = {time:.1f} s")
                break

            plt.pause(0.001)

    except KeyboardInterrupt:
        print("Simulation stopped by user.")


if __name__ == "__main__":
    main()