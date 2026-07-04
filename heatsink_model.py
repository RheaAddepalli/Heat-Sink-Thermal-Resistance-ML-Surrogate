"""
Heat-Sink Thermal Resistance Model
-----------------------------------
Implements the junction-to-ambient thermal resistance network described in the
provided engineering report (die -> TIM -> heat-sink base -> forced-convection fins).

R_total = R_jc + R_tim + R_cond(base) + R_conv(fins)
T_junction = T_ambient + Q * R_total

Geometry and material constants below are taken directly from the report's
worked example (150 W base case). TDP, air velocity, and TIM conductivity are
the three variables we sweep for the ML surrogate model.
"""

import math

# ---------------------------------------------------------------------------
# Fixed geometry / material constants (from the report)
# ---------------------------------------------------------------------------
# Die
L_die = 0.0525          # m
W_die = 0.045           # m
A_die = L_die * W_die   # m^2  

# Heat sink base
SINK_LENGTH = 0.09       # m  
SINK_WIDTH = 0.116       # m
BASE_THICKNESS = 0.0025  # m
BASE_AREA = SINK_LENGTH * SINK_WIDTH  # m^2

# Fins
N_FINS = 60
FIN_THICKNESS = 0.0008   # m
FIN_HEIGHT = 0.0245      # m
OVERALL_HEIGHT = 0.027   # m

# Fin (channel) spacing
S_F = (SINK_WIDTH - N_FINS * FIN_THICKNESS) / (N_FINS - 1)  # m

# Material properties
K_AL = 167.0             # W/m.K, Al 6061-T6

# TIM
T_TIM = 0.0001           # m (0.1 mm grease layer thickness, fixed)

# Junction-to-case resistance (datasheet-typical, fixed)
R_JC = 0.1               # degC/W

# Air properties @ 25 degC (assumed constant across the sweep - see limitations)
K_AIR = 0.0262           # W/m.K
NU_AIR = 1.57e-5         # m^2/s (kinematic viscosity)
PR_AIR = 0.71
T_AMBIENT = 25.0         # degC


def compute_thermal_state(tdp_w: float, air_velocity_ms: float, k_tim: float) -> dict:
    """
    Compute the full thermal resistance breakdown and junction temperature
    for a given heat load, air velocity, and TIM conductivity.
    """
    # --- TIM resistance ---
    r_tim = T_TIM / (k_tim * A_die)

    # --- Base conduction resistance ---
    r_cond = BASE_THICKNESS / (K_AL * A_die)

    # --- Convection: Reynolds number based on fin-channel spacing ---
    reynolds = air_velocity_ms * S_F / NU_AIR

    # --- Nusselt number: laminar (Sieder-Tate style) vs turbulent (Dittus-Boelter) ---
    if reynolds < 2300:
        nusselt = 1.86 * (reynolds * PR_AIR * (2 * S_F) / SINK_LENGTH) ** (1 / 3)
    else:
        nusselt = 0.023 * reynolds ** 0.8 * PR_AIR ** 0.3

    d_h = 2 * S_F  # = 2*Sf, exactly as given: h_convection = Nu * k_air / (2*Sf)
    h_conv = nusselt * K_AIR / d_h  # W/m^2.K

    # --- Total area for convection (A_total) ---
    # The report names A_total ("Total area for convection") but does not give
    # its formula explicitly. Taken literally as the total exposed fin surface
    # area (both faces of every fin, over the sink length) - no efficiency or
    # other correction added beyond what the report specifies.
    a_total = N_FINS * 2 * FIN_HEIGHT * SINK_LENGTH

    r_conv = 1 / (h_conv * a_total)
    r_hs = r_cond + r_conv

    r_total = R_JC + r_tim + r_hs
    t_junction = T_AMBIENT + tdp_w * r_total

    return {
        "tdp_w": tdp_w,
        "air_velocity_ms": air_velocity_ms,
        "k_tim": k_tim,
        "reynolds": reynolds,
        "nusselt": nusselt,
        "h_conv_w_m2k": h_conv,
        "a_total_m2": a_total,
        "r_jc": R_JC,
        "r_tim": r_tim,
        "r_cond": r_cond,
        "r_conv": r_conv,
        "r_hs": r_hs,
        "r_total_degC_per_W": r_total,
        "t_junction_degC": t_junction,
    }


if __name__ == "__main__":
    # Sanity check against the report's reference base case: TDP=150W, V=1 m/s, k_tim=4
    base = compute_thermal_state(150.0, 1.0, 4.0)
    print("Base case check (TDP=150W, V=1m/s, k_tim=4 W/m.K):")
    for k, v in base.items():
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")
    print()
    print("Report reference: R_total = 0.373043 degC/W, T_junction = 80.95652 degC")
