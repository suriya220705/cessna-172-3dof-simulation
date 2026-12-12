import numpy as np
import pandas as pd


def load_aero_data(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 4:
                continue
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                continue

    if not rows:
        raise ValueError("4 columns-oda number rows kidaikkala. Data file check pannu.")

    df = pd.DataFrame(rows, columns=["alpha_deg", "Cm", "CD", "CL"])
    return df.sort_values("alpha_deg").reset_index(drop=True)


def get_coefficients(df, alpha_deg):
    CL = np.interp(alpha_deg, df["alpha_deg"], df["CL"])
    CD = np.interp(alpha_deg, df["alpha_deg"], df["CD"])
    Cm = np.interp(alpha_deg, df["alpha_deg"], df["Cm"])
    return CL, CD, Cm