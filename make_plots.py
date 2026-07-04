import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("heatsink_dataset.csv")
imp = pd.read_csv("feature_importance.csv", index_col=0)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

imp.plot(kind="bar", ax=axes[0])
axes[0].set_title("Random Forest Feature Importance (Sensitivity)")
axes[0].set_ylabel("Importance")
axes[0].set_xticklabels(["TDP", "Air velocity", "k_TIM"], rotation=0)

sub = df[df["k_tim"].round(2) == round(df["k_tim"].unique()[len(df["k_tim"].unique())//2], 2)]
for tdp_val in [30, 140, 250]:
    s = sub[sub["tdp_w"] == sub["tdp_w"].unique()[abs(sub["tdp_w"].unique() - tdp_val).argmin()]]
    axes[1].plot(s["air_velocity_ms"], s["r_total_degC_per_W"], marker="o", ms=2, label=f"TDP≈{s['tdp_w'].iloc[0]:.0f}W")
axes[1].set_xlabel("Air velocity (m/s)")
axes[1].set_ylabel("R_total (°C/W)")
axes[1].set_title("R_total vs Air Velocity")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("sensitivity_plots.png", dpi=150)
print("saved sensitivity_plots.png")
