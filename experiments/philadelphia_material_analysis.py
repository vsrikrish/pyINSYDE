
"""Compare Philadelphia building damage under alternative material assumptions.

This analysis holds building characteristics and flood conditions constant
while changing the assumed building material (reinforced concrete, masonry,
or wood).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pyinsyde.v2.model import create_building, compute_damage


# ---------------------------------------------------------
# 1. PATHS AND SETTINGS
# ---------------------------------------------------------

INPUT_DIR = Path("experiments/philadelphia_scenarios")
OUTPUT_DIR = Path("experiments/philadelphia_material_analysis")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MATERIAL_FILES = {
    "reinforced_concrete": "reinforced_concrete.csv",
    "masonry": "masonry.csv",
    "wood": "wood.csv",
}

# Both conditions use the same water depth, duration,
# sediment concentration, and pollutant indicator.
HAZARD_SCENARIOS = {
    "lower_velocity": {
        "he": 3.0,
        "v": 0.5,
        "d": 24,
        "s": 0.05,
        "q": 1,
    },
    "higher_velocity": {
        "he": 3.0,
        "v": 2.5,
        "d": 24,
        "s": 0.05,
        "q": 1,
    },
}


# ---------------------------------------------------------
# 2. BUILDING DATA CONVERSION
# ---------------------------------------------------------

def make_building_data(row):
    """Convert one Philadelphia CSV row into pyINSYDE inputs."""

    return {
        "FA": float(row["FA"]),
        "EP": float(row["EP"]),
        "IH": float(row["IH"]),
        "BH": float(row["BH"]),
        "NF": int(round(float(row["NF"]))),
        "BT": int(row["BT"]),
        "BS": int(row["BS"]),
        "PD": int(row["PD"]),
        "PT": int(row["PT"]),
        "YY": int(round(float(row["YY"]))),
    }


# ---------------------------------------------------------
# 3. LOAD MATERIAL SCENARIOS
# ---------------------------------------------------------

material_data = {}

for material, filename in MATERIAL_FILES.items():
    filepath = INPUT_DIR / filename

    if not filepath.exists():
        raise FileNotFoundError(f"Missing input file: {filepath}")

    df = pd.read_csv(filepath)

    if df.empty:
        raise ValueError(f"No building records found in {filepath}")

    material_data[material] = df

    print(f"Loaded {material}: {len(df):,} buildings")


# ---------------------------------------------------------
# 4. CALCULATE DAMAGE
# ---------------------------------------------------------

results = []
errors = []

for material, df in material_data.items():

    print(f"\nCalculating damage for {material}...")

    for index, row in df.iterrows():

        building_id = row.get("bfid", index)

        try:
            building_data = make_building_data(row)
            building = create_building(building_data)

            for hazard_name, hazard in HAZARD_SCENARIOS.items():

                damage = compute_damage(
                    building,
                    **hazard
                )

                result = {
                    "bfid": building_id,
                    "material": material,
                    "hazard_scenario": hazard_name,
                    "he": hazard["he"],
                    "v": hazard["v"],
                    "d": hazard["d"],
                    "s": hazard["s"],
                    "q": hazard["q"],
                    "absDamage": float(damage["absDamage"]),
                    "relDamage": float(damage["relDamage"]),
                    "waterLevel": float(damage["waterLevel"]),
                }

                # Save damage by major group.
                for group, value in damage["groupDamage"].items():
                    result[group] = float(value)

                # Save individual structural components.
                for component in ("S1", "S2", "S3"):
                    result[component] = float(
                        damage["componentDamage"][component]
                    )

                results.append(result)

        except Exception as exc:
            errors.append({
                "bfid": building_id,
                "material": material,
                "error": str(exc),
            })

    print(f"Completed {material}")


# ---------------------------------------------------------
# 5. SAVE BUILDING-LEVEL RESULTS
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

results_path = OUTPUT_DIR / "building_damage_results.csv"
results_df.to_csv(results_path, index=False)

print(f"\nSaved building-level results: {results_path}")

if errors:
    pd.DataFrame(errors).to_csv(
        OUTPUT_DIR / "calculation_errors.csv",
        index=False
    )

    print(f"Calculation errors: {len(errors):,}")
else:
    print("No calculation errors.")


# ---------------------------------------------------------
# 6. MATERIAL DAMAGE SUMMARY
# ---------------------------------------------------------

summary_rows = []

damage_columns = [
    "absDamage",
    "relDamage",
    "dmgCleanUp",
    "dmgRemoval",
    "dmgNonStructural",
    "dmgStructural",
    "dmgFinishing",
    "dmgSystems",
    "S1",
    "S2",
    "S3",
]

for (hazard_name, material), group in results_df.groupby(
    ["hazard_scenario", "material"]
):

    for column in damage_columns:

        values = group[column].dropna()

        summary_rows.append({
            "hazard_scenario": hazard_name,
            "material": material,
            "damage_measure": column,
            "mean": values.mean(),
            "median": values.median(),
            "std": values.std(),
            "p05": values.quantile(0.05),
            "p95": values.quantile(0.95),
            "minimum": values.min(),
            "maximum": values.max(),
            "building_count": len(values),
        })

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "material_damage_summary.csv",
    index=False
)


# ---------------------------------------------------------
# 7. BUILDING-BY-BUILDING MATERIAL COMPARISON
# ---------------------------------------------------------

paired_rows = []

for hazard_name, hazard_df in results_df.groupby("hazard_scenario"):

    pivot = hazard_df.pivot_table(
        index="bfid",
        columns="material",
        values="absDamage",
        aggfunc="first",
    )

    required_materials = list(MATERIAL_FILES.keys())
    pivot = pivot.dropna(subset=required_materials)

    for material in required_materials:
        if material == "reinforced_concrete":
            continue

        pivot[f"{material}_minus_concrete"] = (
            pivot[material] - pivot["reinforced_concrete"]
        )

        pivot[f"{material}_percent_vs_concrete"] = np.where(
            pivot["reinforced_concrete"] != 0,
            100 * (
                pivot[material] - pivot["reinforced_concrete"]
            ) / pivot["reinforced_concrete"],
            np.nan,
        )

    pivot["material_damage_range"] = (
        pivot[required_materials].max(axis=1)
        - pivot[required_materials].min(axis=1)
    )

    pivot["material_damage_std"] = (
        pivot[required_materials].std(axis=1)
    )

    pivot["hazard_scenario"] = hazard_name

    paired_rows.append(pivot.reset_index())


paired_df = pd.concat(paired_rows, ignore_index=True)

paired_df.to_csv(
    OUTPUT_DIR / "building_material_comparison.csv",
    index=False
)


# ---------------------------------------------------------
# 8. MATERIAL-RELATED UNCERTAINTY SUMMARY
# ---------------------------------------------------------

uncertainty_rows = []

for hazard_name, group in results_df.groupby("hazard_scenario"):

    pivot = group.pivot_table(
        index="bfid",
        columns="material",
        values="absDamage",
        aggfunc="first",
    )

    pivot = pivot.dropna(subset=list(MATERIAL_FILES.keys()))

    material_variance = pivot.var(axis=1, ddof=0)
    material_range = pivot.max(axis=1) - pivot.min(axis=1)

    pooled_variance = group["absDamage"].var(ddof=0)

    mean_material_variance = material_variance.mean()

    material_variance_share = (
        mean_material_variance / pooled_variance
        if pooled_variance > 0
        else np.nan
    )

    uncertainty_rows.append({
        "hazard_scenario": hazard_name,
        "building_count": len(pivot),
        "mean_within_building_material_variance":
            mean_material_variance,
        "mean_material_damage_range":
            material_range.mean(),
        "median_material_damage_range":
            material_range.median(),
        "mean_material_damage_std":
            np.sqrt(mean_material_variance),
        "pooled_damage_variance":
            pooled_variance,
        "material_variance_share_of_pooled_variance":
            material_variance_share,
    })

uncertainty_df = pd.DataFrame(uncertainty_rows)

uncertainty_df.to_csv(
    OUTPUT_DIR / "material_uncertainty_summary.csv",
    index=False
)


# ---------------------------------------------------------
# 9. PRINT FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("PHILADELPHIA MATERIAL ANALYSIS COMPLETE")
print("=" * 60)

print(f"Total damage calculations: {len(results_df):,}")
print(f"Buildings with calculation errors: {len(errors):,}")

print("\nMean absolute damage by material and hazard:")

mean_damage = results_df.pivot_table(
    index="hazard_scenario",
    columns="material",
    values="absDamage",
    aggfunc="mean",
)

print(mean_damage.round(2).to_string())

print("\nMaterial uncertainty summary:")

print(uncertainty_df.round(4).to_string(index=False))

print(f"\nAll outputs saved to: {OUTPUT_DIR.resolve()}")
