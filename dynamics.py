import numpy as np
import aircraft_params as ap
from aerodynamic_model import get_coefficients


def derivatives(state, df, T=0.0, cm_trim=0.0, verbose=False):
    u, w, q, theta, x, h = state

    V = np.hypot(u, w)
    alpha = np.arctan2(w, u)                 # radian
    qbar = 0.5 * ap.rho * V**2

    CL, CD, Cm = get_coefficients(df, np.degrees(alpha))   # table degrees-la
    Cm = Cm + cm_trim   # trim offset, acts like an elevator setting
    
    L = qbar * ap.S * CL
    D = qbar * ap.S * CD
    M = qbar * ap.S * ap.c * Cm
    # important formula used

    X = -D * np.cos(alpha) + L * np.sin(alpha)
    Z = -D * np.sin(alpha) - L * np.cos(alpha)

    u_dot = (X + T) / ap.m - ap.g * np.sin(theta) - q * w
    w_dot = Z / ap.m + ap.g * np.cos(theta) + q * u
    q_dot = M / ap.Iyy
    theta_dot = q
    x_dot = u * np.cos(theta) + w * np.sin(theta)
    h_dot = u * np.sin(theta) - w * np.cos(theta)

    if verbose:
        print(f"V={V:.3f}  alpha={np.degrees(alpha):.4f} deg  qbar={qbar:.2f}")
        print(f"CL={CL:.4f}  CD={CD:.4f}  Cm={Cm:.4f}")
        print(f"L={L:.1f}  D={D:.1f}  M={M:.1f}")
        print(f"X={X:.1f}  Z={Z:.1f}")

    return np.array([u_dot, w_dot, q_dot, theta_dot, x_dot, h_dot])