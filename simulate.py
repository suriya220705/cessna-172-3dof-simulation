import numpy as np
import matplotlib.pyplot as plt
from aerodynamic_model import load_aero_data
from dynamics import derivatives


def simulate(state0, df, T, t_end=10.0, dt=0.001):
    n = int(t_end / dt)
    t = np.zeros(n + 1)
    s = np.zeros((n + 1, 6))
    s[0] = state0
    for i in range(n):
        s[i + 1] = s[i] + derivatives(s[i], df, T) * dt    # Euler = hand calc
        t[i + 1] = t[i] + dt
    return t, s


df = load_aero_data("data/cessna_aero_data.txt")

V = 40.0
alpha0 = np.radians(5.7477)
state0 = [V * np.cos(alpha0), V * np.sin(alpha0), 0.0, alpha0, 0.0, 0.0]

t, s = simulate(state0, df, T=793.0)

alpha = np.degrees(np.arctan2(s[:, 1], s[:, 0]))

fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
ax[0, 0].plot(t, s[:, 0], label="u"); ax[0, 0].plot(t, s[:, 1], label="w")
ax[0, 0].set_ylabel("speed (m/s)"); ax[0, 0].legend()
ax[0, 1].plot(t, np.degrees(s[:, 3]), label="theta"); ax[0, 1].plot(t, alpha, label="alpha")
ax[0, 1].set_ylabel("angle (deg)"); ax[0, 1].legend()
ax[1, 0].plot(t, s[:, 5]); ax[1, 0].set_ylabel("altitude change h (m)")
ax[1, 1].plot(t, s[:, 2]); ax[1, 1].set_ylabel("q (rad/s)")
for a in ax[1]:
    a.set_xlabel("time (s)")
for a in ax.flat:
    a.grid(True)
plt.tight_layout()
plt.show()
print("final u, w   :", s[-1, 0], s[-1, 1])
print("final theta  :", np.degrees(s[-1, 3]), "deg")
print("final alpha  :", alpha[-1], "deg")
print("altitude chg :", s[-1, 5], "m")
print("distance     :", s[-1, 4], "m")
print("theta max/min:", np.degrees(s[:, 3].max()), np.degrees(s[:, 3].min()))