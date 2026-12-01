from pathlib import Path
import re

import geopandas as gpd
import numpy as np
import pandas as pd

from pyinsyde.v2.model import create_building


DATA_DIR = Path(
    "/Users/robesonbennett/Downloads/interim_extracted/interim/exp/42101"
)

OUTPUT_DIR = Path("experiments/philadelphia_scenarios")

SQFT_TO_M2 = 0.09290304
FT_TO_M = 0.3048

MATERIAL_SCENARIOS = {
    "reinforced_concrete": 1,
    "masonry": 2,
    "wood": 3,
}

FIXED_INPUTS = {
    "IH": 3.0,
    "BH": 2.0,
    "PD": 1,
    "PT": 1,
}


def parse_stories(value):
    """Convert Philadelphia story values into a numeric floor count."""
    if pd.isna(value):
        return np.nan

    value = str(value).strip()

    match = re.search(r"\d+(\.\d+)?", value)

    if not match:
        return np.nan

    return max(1, int(round(float(match.group()))))


def map_building_type(value):
    """Map Philadelphia building descriptions to INSYDE building types."""
    if pd.isna(value):
        return np.nan

    value = str(value).upper().strip()

    if value.startswith("DET"):
        return 1

    if value.startswith("SEMI/DET") or value.startswith("S/D"):
        return 2

    if value.startswith("ROW"):
        return 2

    if (
        value.startswith("APT")
        or "CONV/APT" in value
        or "RES CONDO" in value
    ):
        return 3

    return np.nan


def prepare_philadelphia():
    """Load Philadelphia residential inventory and derive building inputs."""
    path = DATA_DIR / "phil_res.gpkg"

    print("Loading Philadelphia residential inventory...")
    gdf = gpd.read_file(path)

    print("Projecting geometry to Pennsylvania State Plane...")
    projected = gdf.to_crs("EPSG:2272")

    # Geometry measurements are in feet in EPSG:2272.
    area_sqft = projected.geometry.area
    perimeter_ft = projected.geometry.length

    mapped = gdf.copy()

    # Convert geometry measurements to INSYDE units.
    mapped["FA"] = area_sqft * SQFT_TO_M2
    mapped["EP"] = perimeter_ft * FT_TO_M

    mapped["NF"] = mapped["stories_n"].apply(parse_stories)
    mapped["BT"] = mapped["bld_type"].apply(map_building_type)
    mapped["YY"] = pd.to_numeric(mapped["year_built"], errors="coerce")

    mapped["geometry_area_sqft"] = area_sqft
    mapped["geometry_perimeter_ft"] = perimeter_ft

    # Require usable geometry and all required observed characteristics.
    valid = (
        mapped.geometry.notna()
        & ~mapped.geometry.is_empty
        & np.isfinite(mapped["FA"])
        & np.isfinite(mapped["EP"])
        & (mapped["FA"] > 0)
        & (mapped["EP"] > 0)
        & mapped["NF"].notna()
        & mapped["BT"].notna()
        & mapped["YY"].notna()
        & (mapped["YY"] > 0)
    )

    excluded = mapped.loc[~valid].copy()
    mapped = mapped.loc[valid].copy()

    mapped["NF"] = mapped["NF"].astype(int)
    mapped["BT"] = mapped["BT"].astype(int)
    mapped["YY"] = mapped["YY"].astype(int)

    return mapped, excluded


def create_scenarios(mapped):
    """Create one record per building for each assumed material."""
    scenario_frames = []

    for scenario_name, material_code in MATERIAL_SCENARIOS.items():
        scenario = mapped.copy()

        scenario["BS"] = material_code
        scenario["material_scenario"] = scenario_name

        for key, value in FIXED_INPUTS.items():
            scenario[key] = value

        scenario_frames.append(scenario)

    return pd.concat(scenario_frames, ignore_index=True)


def validate_buildings(scenarios):
    """Check that scenario records can instantiate INSYDE buildings."""
    columns = [
        "FA", "EP", "IH", "BH", "NF",
        "BT", "BS", "PD", "PT", "YY"
    ]

    results = []

    for scenario_name, group in scenarios.groupby("material_scenario"):
        failures = []

        for index, row in group.head(100).iterrows():
            building_data = {
                column: row[column]
                for column in columns
            }

            try:
                create_building(building_data)
            except Exception as exc:
                failures.append({
                    "scenario": scenario_name,
                    "row_index": index,
                    "error": str(exc),
                })

        results.append({
            "scenario": scenario_name,
            "records_checked": min(100, len(group)),
            "failures": len(failures),
        })

        if failures:
            pd.DataFrame(failures).to_csv(
                OUTPUT_DIR / f"{scenario_name}_failures.csv",
                index=False,
            )

    return pd.DataFrame(results)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mapped, excluded = prepare_philadelphia()

    scenarios = create_scenarios(mapped)

    validation = validate_buildings(scenarios)

    # Save the base inventory without geometry.
    mapped.drop(columns="geometry").to_csv(
        OUTPUT_DIR / "philadelphia_mapped_base.csv",
        index=False,
    )

    excluded.drop(columns="geometry").to_csv(
        OUTPUT_DIR / "excluded_records.csv",
        index=False,
    )

    # Save each material scenario separately.
    for scenario_name in MATERIAL_SCENARIOS:
        subset = scenarios[
            scenarios["material_scenario"] == scenario_name
        ]

        subset.drop(columns="geometry").to_csv(
            OUTPUT_DIR / f"{scenario_name}.csv",
            index=False,
        )

    scenarios.drop(columns="geometry").to_csv(
        OUTPUT_DIR / "all_material_scenarios.csv",
        index=False,
    )

    validation.to_csv(
        OUTPUT_DIR / "validation_summary.csv",
        index=False,
    )

    summary = pd.DataFrame({
        "metric": [
            "Philadelphia residential records",
            "Usable base buildings",
            "Excluded records",
            "Material scenarios",
            "Total scenario records",
        ],
        "value": [
            len(mapped) + len(excluded),
            len(mapped),
            len(excluded),
            len(MATERIAL_SCENARIOS),
            len(scenarios),
        ],
    })

    summary.to_csv(
        OUTPUT_DIR / "mapping_summary.csv",
        index=False,
    )

    print("\n================================")
    print("PHILADELPHIA MAPPING COMPLETE")
    print("================================")
    print(summary.to_string(index=False))

    print("\nValidation:")
    print(validation.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
