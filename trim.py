"""Find the trim condition for steady level flight."""

import numpy as np
from scipy.optimize import fsolve

from dynamics import derivatives


def find_trim(aero_data, speed, guess=(5.0, 800.0, 0.1)):
    """
    Solve for [alpha_deg, thrust_N, cm_trim] such that
    u_dot = w_dot = q_dot = 0 at the given speed (level flight).
    """

    def residuals(x):
        alpha_deg, thrust, cm_trim = x
        alpha = np.radians(alpha_deg)
        state = np.array([speed * np.cos(alpha), speed * np.sin(alpha),
                          0.0, alpha, 0.0, 0.0])
        rates = derivatives(state, aero_data, thrust, cm_trim)
        return [rates[0], rates[1], rates[2]]

    solution, _, status, message = fsolve(residuals, guess, full_output=True)
    if status != 1:
        raise RuntimeError(f"Trim not found: {message}")
    return solution