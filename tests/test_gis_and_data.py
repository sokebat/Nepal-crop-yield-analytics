"""Tests for CSV/Parquet processed tables and updated Nepal GIS boundaries."""

import json

import pandas as pd

from src.config import (
    AGROZONE_SEASON_PATH,
    BOUNDARY_PATH,
    CLIMATOLOGY_PATH,
    COORDS_PATH,
    CROP_YIELDS_PATH,
    DISTRICT_SEASON_PATH,
    DISTRICTS_PATH,
    NATIONAL_SEASON_PATH,
    csv_path_for,
)


def test_nepal_districts_geojson_has_77_districts():
    assert BOUNDARY_PATH.exists(), f"Boundary file missing: {BOUNDARY_PATH}"
    data = json.loads(BOUNDARY_PATH.read_text())
    assert data.get("type") == "FeatureCollection"
    assert len(data["features"]) == 77


def test_darchula_includes_limpiyadhura_and_lipulekh():
    """Ensure the updated map reflects Nepal's official northern boundary in Darchula."""
    data = json.loads(BOUNDARY_PATH.read_text())
    darchula_feats = [
        f
        for f in data["features"]
        if f.get("properties", {}).get("district") == "Darchula"
        or f.get("properties", {}).get("district_id") == "NPL-016"
    ]
    assert len(darchula_feats) == 1
    feat = darchula_feats[0]
    coords = feat["geometry"]["coordinates"]

    pts = []

    def extract_pts(c):
        if isinstance(c[0], (int, float)):
            pts.append(c)
        else:
            for sub in c:
                extract_pts(sub)

    extract_pts(coords)
    lats = [p[1] for p in pts]

    # Pre-2020 boundary capped Darchula at ~30.25°N.
    # The official revised boundary including Lipulekh and Limpiyadhura extends past 30.45°N.
    max_lat = max(lats)
    assert max_lat > 30.45, f"Darchula maximum latitude {max_lat} is too low; missing Limpiyadhura/Lipulekh"


def test_geojson_ids_match_district_coords():
    coords = pd.read_csv(COORDS_PATH)
    data = json.loads(BOUNDARY_PATH.read_text())
    geojson_ids = {f["properties"]["district_id"] for f in data["features"]}
    coord_ids = set(coords["district_id"])
    assert geojson_ids == coord_ids


def test_processed_csv_and_parquet_row_counts():
    expected_counts = {
        DISTRICTS_PATH: 77,
        DISTRICT_SEASON_PATH: 6622,
        NATIONAL_SEASON_PATH: 85,
        AGROZONE_SEASON_PATH: 255,
        CLIMATOLOGY_PATH: 1134,
    }
    for parquet_path, expected_count in expected_counts.items():
        csv_path = csv_path_for(parquet_path)
        assert csv_path.exists(), f"Missing CSV file: {csv_path}"
        assert parquet_path.exists(), f"Missing Parquet file: {parquet_path}"
        csv_df = pd.read_csv(csv_path)
        parquet_df = pd.read_parquet(parquet_path)
        assert len(csv_df) == expected_count
        assert len(parquet_df) == expected_count
        assert list(csv_df.columns) == list(parquet_df.columns)

    yields_csv = csv_path_for(CROP_YIELDS_PATH)
    assert yields_csv.exists(), f"Missing CSV file: {yields_csv}"
    assert len(pd.read_csv(yields_csv)) == 86


def test_analytical_subsets_from_parquet_and_csv():
    dist_seasons = pd.read_parquet(DISTRICT_SEASON_PATH)

    droughts_1997 = dist_seasons[
        (dist_seasons["year"] == 1997)
        & (dist_seasons["crop"] == "maize")
        & (dist_seasons["dry_days_z"] >= 1.5)
    ]
    assert len(droughts_1997) > 0

    darchula = dist_seasons[
        (dist_seasons["district_id"] == "NPL-016") & (dist_seasons["crop"] == "maize")
    ].sort_values("year")
    assert len(darchula) == 43
    assert darchula["district"].iloc[0] == "Darchula"

    national = pd.read_parquet(NATIONAL_SEASON_PATH)
    maize_nat = national[national["crop"] == "maize"]
    assert len(maize_nat) == 43
    assert "yield_kg_ha" in maize_nat.columns
    assert "rain_mm_z" in maize_nat.columns
