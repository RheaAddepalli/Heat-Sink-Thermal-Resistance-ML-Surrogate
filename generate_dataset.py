"""
Parameter sweep over TDP, air velocity, and TIM conductivity.
Generates a CSV dataset used to train the ML surrogate models.
"""

import csv
import numpy as np
from heatsink_model import compute_thermal_state

# Parameter ranges (as specified in the assignment)
TDP_RANGE = np.linspace(30, 250, 30)          # W
VELOCITY_RANGE = np.linspace(0.5, 15, 30)     # m/s
K_TIM_RANGE = np.linspace(1, 12, 15)          # W/m.K

OUT_PATH = "heatsink_dataset.csv"

FIELDNAMES = [
    "tdp_w", "air_velocity_ms", "k_tim",
    "reynolds", "nusselt", "h_conv_w_m2k", "a_total_m2",
    "r_jc", "r_tim", "r_cond", "r_conv", "r_hs",
    "r_total_degC_per_W", "t_junction_degC",
]


def main():
    rows = []
    for tdp in TDP_RANGE:
        for v in VELOCITY_RANGE:
            for k_tim in K_TIM_RANGE:
                state = compute_thermal_state(float(tdp), float(v), float(k_tim))
                rows.append(state)

    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
