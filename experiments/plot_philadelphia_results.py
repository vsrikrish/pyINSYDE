
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("experiments/philadelphia_material_analysis")
OUT = BASE / "figures"
OUT.mkdir(exist_ok=True)

# Load existing experiment results
summary = pd.read_csv(BASE / "material_damage_summary.csv")
comparison = pd.read_csv(BASE / "building_material_comparison.csv")

# -----------------------------------------
# FIGURE 1: Mean absolute damage
# -----------------------------------------

absolute = summary[summary["damage_measure"] == "absDamage"]

pivot = absolute.pivot(
    index="material",
    columns="hazard_scenario",
    values="mean"
)

ax = pivot.plot(kind="bar", figsize=(10, 6))

ax.set_title("Mean Predicted Flood Damage by Building Material")
ax.set_xlabel("Assumed Building Material")
ax.set_ylabel("Mean Absolute Damage (€)")
ax.legend(title="Flood Scenario")
ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig(OUT / "figure1_mean_absolute_damage.png", dpi=300)
plt.close()

# -----------------------------------------
# FIGURE 2: Building-level material uncertainty
# -----------------------------------------

scenarios = ["lower_velocity", "higher_velocity"]

data = [
    comparison.loc[
        comparison["hazard_scenario"] == scenario,
        "material_damage_range"
    ].dropna()
    for scenario in scenarios
]

fig, ax = plt.subplots(figsize=(9, 6))

ax.boxplot(
    data,
    labels=["Lower velocity", "Higher velocity"],
    showfliers=False
)

ax.set_title("Building-Level Damage Range Across Material Assumptions")
ax.set_xlabel("Flood Scenario")
ax.set_ylabel("Absolute Damage Range Across Materials (€)")

plt.tight_layout()
plt.savefig(OUT / "figure2_material_uncertainty.png", dpi=300)
plt.close()

print("FIGURES CREATED SUCCESSFULLY")
print("Saved to:", OUT.resolve())
print("Figure 1: Mean absolute damage")
print("Figure 2: Building-level material uncertainty")
