import matplotlib.pyplot as plt
from aerodynamic_model import load_aero_data, get_coefficients

df = load_aero_data("data/cessna_aero_data.txt")
print(df.shape)
print(df.head())

CL, CD, Cm = get_coefficients(df, 0.0)
print("alpha = 0 -> CL =", CL, " CD =", CD, " Cm =", Cm)

fig, ax = plt.subplots(3, 1, sharex=True)
ax[0].plot(df["alpha_deg"], df["CL"]); ax[0].set_ylabel("CL")
ax[1].plot(df["alpha_deg"], df["CD"]); ax[1].set_ylabel("CD")
ax[2].plot(df["alpha_deg"], df["Cm"]); ax[2].set_ylabel("Cm")
ax[2].set_xlabel("alpha (deg)")
for a in ax:
    a.grid(True)
plt.show()