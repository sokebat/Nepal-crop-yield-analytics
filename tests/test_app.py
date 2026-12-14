"""Tests for Streamlit Web GIS Application assets and scenario logic."""

import json

import pandas as pd

from src.config import (
    BOUNDARY_PATH,
    DISTRICT_SEASON_PATH,
    ECONOMETRIC_RESULTS_PATH,
    ML_METRICS_PATH,
    NATIONAL_SEASON_PATH,
    SHAP_ATTRIBUTIONS_PATH,
    YIELD_PREDICTIONS_PATH,
    csv_path_for,
)


def test_app_required_assets_exist():
    assert BOUNDARY_PATH.exists()
    for path in (
        DISTRICT_SEASON_PATH,
        NATIONAL_SEASON_PATH,
        ECONOMETRIC_RESULTS_PATH,
        ML_METRICS_PATH,
        YIELD_PREDICTIONS_PATH,
        SHAP_ATTRIBUTIONS_PATH,
    ):
        assert path.exists(), f"Missing Parquet asset: {path}"
        assert csv_path_for(path).exists(), f"Missing CSV asset: {csv_path_for(path)}"


def test_app_geojson_matches_district_season():
    with open(BOUNDARY_PATH, "r") as f:
        geojson = json.load(f)
    geojson_ids = {feat["properties"]["district_id"] for feat in geojson["features"]}

    dist_seasons = pd.read_parquet(DISTRICT_SEASON_PATH)
    panel_ids = set(dist_seasons["district_id"])

    assert geojson_ids == panel_ids
    assert len(geojson_ids) == 77


def test_what_if_scenario_simulation_logic():
    coef_df = pd.read_parquet(ECONOMETRIC_RESULTS_PATH)
    maize_coefs = coef_df[coef_df["crop"] == "maize"].set_index("variable")["coef"].to_dict()

    # Simulate a +1.0 SD rainfall shock: should increase maize yield
    delta_rain = 1.0
    impact = delta_rain * maize_coefs["rain_mm_z"]
    assert impact > 100.0, f"Expected positive maize rainfall impact > 100 kg/ha, got {impact}"

    # Simulate a +1.0 SD dry days shock: should decrease wheat yield
    wheat_coefs = coef_df[coef_df["crop"] == "wheat"].set_index("variable")["coef"].to_dict()
    delta_dry = 1.0
    wheat_impact = delta_dry * wheat_coefs["dry_days_z"]
    assert wheat_impact < -50.0, f"Expected negative wheat dry days impact < -50 kg/ha, got {wheat_impact}"

