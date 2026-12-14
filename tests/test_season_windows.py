"""Calendar length of the maize and wheat windows."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.config import CROPS, ZSCORE_VARIABLES
from src.feature_engineering import (
    apply_zscores,
    build_district_seasons,
    climatology,
    expected_season_days,
)


def test_maize_window_is_122_days():
    assert expected_season_days("maize", 1991) == 122
    assert expected_season_days("maize", 2020) == 122
    start = date(1991, 6, 1)
    end = date(1991, 9, 30)
    assert (end - start).days + 1 == 122


def test_wheat_window_includes_leap_day_in_the_harvest_year():
    assert expected_season_days("wheat", 2019) == 151
    assert expected_season_days("wheat", 2020) == 152
    assert expected_season_days("wheat", 2000) == 152
    # 1900 is not a leap year, so the wheat window that contains February 1900
    # stays at 151 days.
    assert expected_season_days("wheat", 1900) == 151


def test_zscores_use_complete_baseline_years_only():
    rows = []
    for year, rain, complete in (
        (1991, 1.0, 1),
        (1992, 2.0, 1),
        (1993, 3.0, 1),
        (1990, 5.0, 1),
        (1994, 9.0, 0),
    ):
        row = {
            "district_id": "NPL-001",
            "crop": "maize",
            "year": year,
            "complete": complete,
        }
        for variable in ZSCORE_VARIABLES:
            row[variable] = rain if variable == "rain_mm" else 0.0
        rows.append(row)
    frame = pd.DataFrame(rows)
    baseline = climatology(frame, ["district_id", "crop"], level="district")
    rain_base = baseline.loc[baseline["variable"].eq("rain_mm")].iloc[0]
    assert rain_base["n_years"] == 3
    assert rain_base["baseline_mean"] == 2.0
    assert rain_base["baseline_std"] == 1.0

    scored = apply_zscores(frame, baseline, ["district_id", "crop"])
    by_year = scored.set_index("year")["rain_mm_z"]
    assert by_year.loc[1991] == -1.0
    assert by_year.loc[1992] == 0.0
    assert by_year.loc[1993] == 1.0
    assert by_year.loc[1990] == 3.0
    assert np.isnan(by_year.loc[1994])


def test_national_zscore_is_not_the_mean_of_district_zscores():
    rows = []
    series = {
        "A": {1991: 0.0, 1992: 0.0, 1993: 3.0},
        "B": {1991: 0.0, 1992: 10.0, 1993: 10.0},
    }
    for district_id, values in series.items():
        for year, rain in values.items():
            row = {"district_id": district_id, "crop": "maize", "year": year, "complete": 1}
            for variable in ZSCORE_VARIABLES:
                row[variable] = rain if variable == "rain_mm" else 0.0
            rows.append(row)
    districts = pd.DataFrame(rows)
    district_base = climatology(districts, ["district_id", "crop"], level="district")
    district_z = apply_zscores(districts, district_base, ["district_id", "crop"])

    national_rows = []
    for year, part in district_z.groupby("year"):
        row = {"crop": "maize", "year": int(year), "complete": 1, "rain_mm": part["rain_mm"].mean()}
        for variable in ZSCORE_VARIABLES:
            if variable != "rain_mm":
                row[variable] = 0.0
        national_rows.append(row)
    national = pd.DataFrame(national_rows)
    national_base = climatology(national, ["crop"], level="national")
    national_z = apply_zscores(national, national_base, ["crop"])

    mean_of_district_z = district_z.loc[district_z["year"].eq(1993), "rain_mm_z"].mean()
    national_1993 = national_z.loc[national_z["year"].eq(1993), "rain_mm_z"].iloc[0]
    assert not np.isclose(mean_of_district_z, national_1993)


def _daily_row(district_id, day, precip, tmax=28.0, tmin=18.0):
    return {
        "district_id": district_id,
        "district": "Test",
        "province": "Test",
        "agro_zone": "Terai",
        "latitude": 27.0,
        "longitude": 85.0,
        "elevation_m": 100.0,
        "date": day,
        "tmax_c": tmax,
        "tmin_c": tmin,
        "precip_mm": precip,
    }


def test_duckdb_assigns_crop_windows_and_extreme_days(tmp_path):
    rows = []
    maize_start = date(1991, 6, 1)
    for offset in range(122):
        day = maize_start + timedelta(days=offset)
        precip = 60.0 if offset == 0 else 0.0
        tmax = 36.0 if offset < 5 else 30.0
        rows.append(_daily_row("NPL-001", day, precip, tmax=tmax, tmin=20.0))

    # A day outside the maize window must not enter the maize season.
    rows.append(_daily_row("NPL-001", date(1991, 5, 31), 100.0, tmax=40.0))

    wheat_start = date(2019, 11, 1)
    wheat_end = date(2020, 3, 31)
    day = wheat_start
    while day <= wheat_end:
        precip = 25.0 if day == date(2020, 1, 2) else 0.0
        tmax = 31.0 if day.month == 3 and day.day <= 4 else 20.0
        rows.append(_daily_row("NPL-001", day, precip, tmax=tmax, tmin=5.0))
        day += timedelta(days=1)

    # November 2020 belongs to wheat harvest year 2021, not 2020.
    rows.append(_daily_row("NPL-001", date(2020, 11, 1), 7.0))

    daily = pd.DataFrame(rows)
    parquet_path = tmp_path / "daily.parquet"
    daily.to_parquet(parquet_path, index=False)

    seasons = build_district_seasons(parquet_path, year_min=1991, year_max=2021)
    maize = seasons.loc[seasons["crop"].eq("maize") & seasons["year"].eq(1991)].iloc[0]
    assert int(maize["n_days"]) == 122
    assert int(maize["expected_days"]) == 122
    assert int(maize["complete"]) == 1
    assert maize["rain_mm"] == 60.0
    assert int(maize["dry_days"]) == 121
    assert int(maize["heavy_rain_days"]) == 1
    assert maize["heavy_rain_threshold_mm"] == CROPS["maize"]["heavy_rain_mm"]
    assert int(maize["heat_days"]) == 5

    wheat_2020 = seasons.loc[seasons["crop"].eq("wheat") & seasons["year"].eq(2020)].iloc[0]
    assert int(wheat_2020["n_days"]) == 152
    assert int(wheat_2020["complete"]) == 1
    assert wheat_2020["rain_mm"] == 25.0
    assert int(wheat_2020["heavy_rain_days"]) == 1
    assert int(wheat_2020["heat_days"]) == 4

    wheat_2021 = seasons.loc[seasons["crop"].eq("wheat") & seasons["year"].eq(2021)].iloc[0]
    assert int(wheat_2021["n_days"]) == 1
    assert int(wheat_2021["complete"]) == 0
    assert wheat_2021["rain_mm"] == 7.0
    assert int(wheat_2021["dry_days"]) == 0


def test_write_parquet_creates_csv_first_and_converts_to_zstd(tmp_path):
    from src.data_loader import write_parquet

    frame = pd.DataFrame(
        {
            "district_id": ["NPL-001"],
            "rain_mm": [12.3456],
            "tmax_c": [33.333],
            "rain_mm_z": [1.23456],
            "dry_days": [40],
        }
    )
    path = write_parquet(frame, tmp_path / "district_season.parquet")
    csv_path = path.with_suffix(".csv")
    loaded_parquet = pd.read_parquet(path)
    loaded_csv = pd.read_csv(csv_path)
    assert path.suffix == ".parquet"
    assert csv_path.exists()
    assert loaded_parquet.loc[0, "rain_mm"] == 12.3
    assert loaded_parquet.loc[0, "tmax_c"] == 33.33
    assert loaded_parquet.loc[0, "rain_mm_z"] == 1.235
    assert loaded_csv.loc[0, "rain_mm"] == 12.3
    assert loaded_csv.loc[0, "tmax_c"] == 33.33
    assert loaded_csv.loc[0, "rain_mm_z"] == 1.235
