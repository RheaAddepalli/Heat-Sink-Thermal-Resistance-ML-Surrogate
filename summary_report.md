# Task 1 — Heat-Sink ML Surrogate Model: Summary Report

## 1. Assumptions & Justifications

The provided document was an engineering reference containing the governing equations and a single 150 W worked example rather than executable source code. Therefore, `heatsink_model.py` implements the thermal resistance network directly from the equations provided in the report.

- **Geometry/material constants held fixed** at the report's reference values
  (die, base, fin dimensions; Al 6061-T6, k = 167 W/m·K; TIM thickness = 0.1 mm;
  R_jc = 0.1 °C/W). Only **TDP, air velocity, and k_TIM** are swept, per the
  assignment.
- **Air properties fixed at 25 °C** (k_air, ν, Pr) across the entire parameter  sweep, as specified in the reference report. In reality, air properties such as thermal conductivity, kinematic viscosity, and Prandtl number vary with temperature. However, since the reference problem assumes a constant ambient temperature of 25 °C and does not model temperature-dependent air properties, treating them as constants is a reasonable simplification that keeps the physics model consistent with the reference formulation.
- **Flow-direction length = 90 mm** (the "Sink Length" dimension) is used as
  the duct length `L` in the Nusselt correlation, since the report gives no
  explicit flow-direction convention.
- **A_total ("total area for convection")** is the one quantity the report
  names but never gives a formula for. It is implemented literally as the
  total exposed fin surface area — both faces of all 60 fins, over the sink
  length: `A_total = N_fins * 2 * Fin_height * Sink_length`. No efficiency or
  other correction is added beyond what the report specifies, since the goal
  was to implement the given formulas exactly rather than introduce
  unrequested assumptions.
- **Laminar/turbulent switch at Re = 2300**, exactly as specified in the report.

## 2. Key Results from the Physics Model

Base case (TDP = 150 W, V = 1 m/s, k_TIM = 4 W/m·K):

| Quantity | This model | Report reference |
|---|---|---|
| R_total | 0.2793 °C/W | 0.3730 °C/W |
| T_junction | 66.9 °C | 80.96 °C |

The model is in the right order of magnitude and shows the correct trends
(R_total drops with higher air velocity and higher k_TIM; T_junction rises
linearly with TDP) but under-predicts resistance by ~25% versus the report's
Excel reference, even after implementing every given formula literally
(R_jc, R_TIM, R_cond, Re, Nu, and h_convection all match the report exactly).
The gap traces to `A_total`, the one term the report names ("Total area for
convection") without giving its derivation — the Excel sheet's underlying
area calculation is evidently different from the literal "both faces of all
fins" interpretation used here (e.g. it may include a fin-efficiency
correction, additional exposed base area, or a different characteristic
length). This is flagged explicitly rather than reverse-engineered to force
a match to the reference number.

Parameter sweep produced **13,500 data points** across:
- TDP: 30–250 W (30 steps)
- Air velocity: 0.5–15 m/s (30 steps)
- k_TIM: 1–12 W/m·K (15 steps)

## 3. ML Surrogate Model Comparison

Two models were trained per target (R_total, T_junction), 80/20 train/test split:

| Target          | Model                         |        MAE |       RMSE |     R² |
| --------------- | ----------------------------- | ---------: | ---------: | -----: |
| R_total (°C/W)  | Polynomial Regression (deg 2) |    0.00765 |    0.01054 | 0.8966 |
| R_total (°C/W)  | Random Forest                 | 7.80×10⁻¹⁶ | 8.87×10⁻¹⁶ | 1.0000 |
| T_junction (°C) | Polynomial Regression (deg 2) |      1.265 |      1.797 | 0.9849 |
| T_junction (°C) | Random Forest                 |      0.094 |      0.262 | 0.9997 |

This near-perfect Random Forest performance is expected because the surrogate was trained on a deterministic dataset generated from the same physics model. Since the dataset contains no experimental noise or measurement uncertainty, the model is effectively learning a fixed mathematical function rather than noisy real-world observations.

**Why these two models:** Polynomial Regression (degree 2) was chosen as a fast, fully interpretable baseline. The underlying physics contains smooth nonlinear relationships (Re→Nu follows a power law, R_conv ∝ 1/h, and T_junction ∝ TDP × R_total), which a degree-2 polynomial expansion can partially capture while remaining computationally inexpensive.

Random Forest was selected because the thermal model also contains a **hard threshold** (the laminar/turbulent transition at Re = 2300) that is difficult for a smooth polynomial model to represent accurately. A tree-based ensemble naturally captures such nonlinearities and discontinuities while also providing feature importance for sensitivity analysis. Its near-perfect performance on this dataset demonstrates that the surrogate has successfully learned the deterministic physics model. However, such performance should not be interpreted as real-world predictive accuracy, and deployment would require validation against independent simulation results or experimental measurements.

## 4. Correlation / Sensitivity Analysis

Pearson correlation and Random Forest feature importance both agree:

- **T_junction** is overwhelmingly driven by **TDP** (correlation 0.94,
  importance 0.89) — expected, since T_junction = T_ambient + TDP·R_total and
  R_total varies far less than TDP across the sweep range.
- **R_total** is most sensitive to **air velocity** (correlation −0.80,
  importance 0.91) — more airflow → higher h → lower convective resistance —
  and only mildly sensitive to **k_TIM** (correlation −0.24, importance 0.09).
  R_total is, by construction of this model, independent of TDP.

## 5. Limitations

- The physics model is a simplified 1D resistance-network approximation; it
  ignores fin-to-fin flow non-uniformity, bypass flow, entrance effects, and
  temperature-dependent air properties.
- ~25% gap vs. the report's single reference point (see §2) means absolute
  values should be treated as directionally correct, not calibrated.
- The ML surrogate is trained and tested on the same deterministic physics
  model (no measurement noise), so its near-perfect R² reflects function-
  approximation quality, not real-world predictive accuracy.
- Only 3 input parameters were swept; other real design variables (fin count,
  fin thickness, base thickness, ambient temperature) were held fixed.

## 6. Areas for Improvement / Optimization

- Calibrate the physics model against the reference Excel implementation or  experimental measurements, if available, to reduce the ~25% difference observed for the reference case. After calibration, regenerate the dataset and retrain the ML surrogate models.
- Add fin count, fin thickness, and base thickness as additional sweep
  variables so the surrogate could double as a **design optimizer**, not just
  a predictor.
- Use Gaussian Process Regression instead of/alongside Random Forest to get
  calibrated uncertainty estimates on predictions, useful for flagging when a
  new design point is out-of-distribution.
- Add real experimental or CFD data points to validate/retrain the surrogate,
  since the current dataset is 100% self-consistent with the same model it's
  trying to approximate.
