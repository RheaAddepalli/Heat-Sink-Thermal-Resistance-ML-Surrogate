"""
ML Surrogate Modeling for Heat-Sink Thermal Resistance & Junction Temperature
-------------------------------------------------------------------------------
Trains and compares two ML models (Linear Regression and Random Forest) to
predict R_total and T_junction from the three input parameters (TDP, air
velocity, k_tim), using the swept dataset as training data. Also produces a
correlation / sensitivity analysis.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("heatsink_dataset.csv")

FEATURES = ["tdp_w", "air_velocity_ms", "k_tim"]
TARGETS = ["r_total_degC_per_W", "t_junction_degC"]

X = df[FEATURES]
X_train, X_test, idx_train, idx_test = train_test_split(
    X, df.index, test_size=0.2, random_state=42
)

results = []
importances = {}

for target in TARGETS:
    y = df[target]
    y_train, y_test = y.loc[idx_train], y.loc[idx_test]

    models = {
        # Model 1: Polynomial (degree 2) Linear Regression.
        # Justification: the underlying physics is nonlinear (Re->Nu->h is a
        # power law, R_conv ~ 1/h, T_junction ~ TDP * R_total), so a plain
        # linear model would underfit. A degree-2 polynomial expansion lets a
        # simple, fast, fully-interpretable linear model capture curvature
        # and pairwise interactions (e.g. TDP * R_total) cheaply.
        "Polynomial Regression (deg=2)": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            LinearRegression(),
        ),
        # Model 2: Random Forest Regressor.
        # Justification: non-parametric, handles the strong nonlinearities
        # and the laminar/turbulent branch (a hard threshold at Re=2300 in
        # the physics) far better than any smooth polynomial can, at the
        # cost of interpretability. Also gives us feature importances for
        # the sensitivity analysis "for free".
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        results.append(
            {"target": target, "model": name, "MAE": mae, "RMSE": rmse, "R2": r2}
        )

        if name == "Random Forest":
            importances[target] = dict(zip(FEATURES, model.feature_importances_))

results_df = pd.DataFrame(results)
results_df.to_csv("model_evaluation_results.csv", index=False)
print("=== Model Evaluation ===")
print(results_df.to_string(index=False))

# --- Correlation analysis (Pearson) ---
corr = df[FEATURES + TARGETS].corr()
corr_subset = corr.loc[FEATURES, TARGETS]
corr_subset.to_csv("correlation_analysis.csv")
print("\n=== Pearson Correlation (features vs targets) ===")
print(corr_subset.to_string())

# --- Feature importance (sensitivity) from Random Forest ---
importance_df = pd.DataFrame(importances)
importance_df.to_csv("feature_importance.csv")
print("\n=== Random Forest Feature Importances (sensitivity) ===")
print(importance_df.to_string())
