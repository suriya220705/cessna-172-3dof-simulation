import numpy as np
from aerodynamic_model import load_aero_data
from dynamics import derivatives

df = load_aero_data("data/cessna_aero_data.txt")

V = 40.0
# initial assumption
alpha0 = np.radians(5.7477)
state = np.array([V * np.cos(alpha0), V * np.sin(alpha0), 0.0, alpha0, 0.0, 0.0])
# order: u, w, q, theta, x, h

d = derivatives(state, df, T=0.0, verbose=True)
print("derivatives [u_dot, w_dot, q_dot, theta_dot, x_dot, h_dot]:")
print(d)

dt = 0.1
print("state after 0.1 s:", state + d * dt)