# Heat-Sink Thermal Resistance ML Surrogate

A physics-informed machine learning project that develops a thermal resistance model for a plate-fin heat sink, generates a synthetic dataset through parameter sweeps, and trains ML surrogate models to rapidly predict thermal resistance and junction temperature.

---

## Project Overview

Thermal simulations based on analytical equations are accurate but can become computationally expensive when evaluating thousands of design combinations. This project demonstrates how a physics-based heat-sink model can be combined with machine learning to build fast surrogate models capable of approximating thermal behavior across different operating conditions.

The workflow consists of:

- Implementing the analytical thermal resistance network.
- Performing parameter sweeps to generate simulation data.
- Training machine learning surrogate models.
- Evaluating prediction accuracy.
- Performing correlation and sensitivity analysis.

---

## Features

- Physics-based heat-sink thermal resistance model
- Parameter sweep across operating conditions
- Automatic dataset generation
- Machine Learning surrogate modeling
- Correlation analysis using Pearson correlation
- Sensitivity analysis using Random Forest feature importance
- Visualization of important engineering insights

---

## Project Structure

```text
Heat-Sink Thermal Resistance ML Surrogate/
│
├── heatsink_model.py
├── generate_dataset.py
├── ml_surrogate.py
├── make_plots.py
│
├── heatsink_dataset.csv
├── model_evaluation_results.csv
├── correlation_analysis.csv
├── feature_importance.csv
│
├── sensitivity_plots.png
├── summary_report.md
└── README.md
```

---

## Methodology

The complete workflow is shown below:

```text
Physics-Based Heat Sink Model
            │
            ▼
Parameter Sweep
(TDP, Air Velocity, TIM Conductivity)
            │
            ▼
Synthetic Dataset Generation
(13,500 Samples)
            │
            ▼
Machine Learning Surrogate Models
│
├── Polynomial Regression
└── Random Forest
            │
            ▼
Model Evaluation
(MAE, RMSE, R²)
            │
            ▼
Correlation & Sensitivity Analysis
```

---

## Physics Model

The thermal resistance network consists of:

```
Junction
    │
    ▼
Junction-to-Case Resistance
    │
    ▼
TIM Resistance
    │
    ▼
Heat Sink Base Conduction
    │
    ▼
Convective Heat Transfer
    │
    ▼
Ambient
```

The total thermal resistance is computed as

```
R_total = R_jc + R_TIM + R_cond + R_conv
```

and junction temperature is calculated as

```
T_junction = T_ambient + TDP × R_total
```

---

## Parameter Sweep

Three parameters were varied:

| Parameter | Range |
|-----------|---------|
| TDP | 30 – 250 W |
| Air Velocity | 0.5 – 15 m/s |
| TIM Conductivity | 1 – 12 W/m·K |

Total dataset size:

```
30 × 30 × 15 = 13,500 samples
```

---

## Machine Learning Models

Two surrogate models were trained.

### Polynomial Regression (Degree 2)

Chosen as a simple and interpretable baseline capable of modeling smooth nonlinear relationships.

### Random Forest Regressor

Chosen because it naturally captures nonlinear behavior and the laminar/turbulent transition in the physics model while also providing feature importance for sensitivity analysis.

---

## Model Performance

### Thermal Resistance Prediction

| Model | MAE | RMSE | R² |
|------|------:|------:|------:|
| Polynomial Regression | 0.00765 | 0.01054 | 0.8966 |
| Random Forest | 7.80×10⁻¹⁶ | 8.87×10⁻¹⁶ | 1.0000 |

### Junction Temperature Prediction

| Model | MAE | RMSE | R² |
|------|------:|------:|------:|
| Polynomial Regression | 1.265 | 1.797 | 0.9849 |
| Random Forest | 0.094 | 0.262 | 0.9997 |

The Random Forest achieved near-perfect performance because the dataset was generated from a deterministic physics model without experimental noise.

---

## Correlation & Sensitivity Analysis

### Pearson Correlation

The analysis shows:

- Junction temperature is primarily influenced by **TDP**.
- Thermal resistance is strongly influenced by **air velocity**.
- TIM conductivity has a moderate influence on thermal resistance.
- Thermal resistance is independent of TDP in the analytical model.

### Random Forest Feature Importance

- Air velocity is the dominant factor affecting thermal resistance.
- TDP is the dominant factor affecting junction temperature.

---

## Results

Generated outputs include:

- `heatsink_dataset.csv`
- `model_evaluation_results.csv`
- `correlation_analysis.csv`
- `feature_importance.csv`
- `sensitivity_plots.png`

---

## Sample Visualization

![Sensitivity Analysis](sensitivity_plots.png)

---

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

---

## How to Run

Generate the dataset:

```bash
python generate_dataset.py
```

Train the ML surrogate models:

```bash
python ml_surrogate.py
```

Generate plots:

```bash
python make_plots.py
```

---

## Assumptions

- Geometry and material properties remain fixed.
- Air properties are assumed constant at 25°C.
- The flow direction follows the sink length provided in the reference model.
- The reference report specifies the total convection area but does not provide its derivation. Therefore, the convection area is approximated as the total exposed surface area of both sides of all fins.
- Laminar and turbulent flow are separated using a Reynolds number of 2300.

---

## Limitations

- Simplified one-dimensional thermal resistance network.
- Constant air properties.
- Convection area is approximated due to missing details in the reference document.
- Dataset generated entirely from analytical equations rather than experimental measurements.

---

## Future Improvements

- Calibrate the physics model using experimental data.
- Extend parameter sweeps to include additional heat sink design variables.
- Investigate Gaussian Process Regression for uncertainty estimation.
- Integrate the surrogate model into an engineering design workflow.
- Validate predictions against CFD simulations or laboratory measurements.

---

## Author

**Rhea Addepalli**

AI/ML Engineer | Machine Learning | Generative AI | Physics-Informed AI