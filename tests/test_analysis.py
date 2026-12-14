"""Tests for agro-zone climate trend analysis, district vulnerability scoring, and figures."""

import pandas as pd

from src.analysis import (
    compute_agrozone_climate_trends,
    compute_district_vulnerability,
    run_analysis_pipeline,
    summarize_climate_yield_findings,
)
from src.config import (
    AGROZONE_HEAT_FIGURE,
    AGROZONE_TRENDS_PATH,
    DISTRICT_VULNERABILITY_PATH,
    MAP_FIGURE_PATH,
    NATIONAL_ANOMALIES_FIGURE,
    csv_path_for,
)


def test_compute_agrozone_climate_trends():
    trends = compute_agrozone_climate_trends()
    assert not trends.empty
    assert set(trends["crop"]) == {"maize", "wheat"}
    assert set(trends["agro_zone"]) == {"Terai", "Hill", "Mountain"}
    assert (trends["n_years"] >= 42).all()

    # Monsoon rainfall shows a statistically significant positive trend across all belts
    maize_rain = trends[(trends["crop"] == "maize") & (trends["variable"] == "rain_mm")]
    assert len(maize_rain) == 3
    assert (maize_rain["slope_per_decade"] > 0).all()
    assert (maize_rain["p_value"] < 0.05).all()


def test_compute_district_vulnerability_covers_all_77_districts():
    vuln = compute_district_vulnerability()
    for crop in ("maize", "wheat"):
        part = vuln[vuln["crop"] == crop]
        assert len(part) == 77
        assert part["vulnerability_index"].between(0.0, 1.0).all()
        assert part["vulnerability_rank"].min() == 1

    # Terai districts dominate maize extreme heat exposure
    maize_top_heat = vuln[vuln["crop"] == "maize"].nlargest(5, "mean_heat_days")
    assert set(maize_top_heat["agro_zone"]) == {"Terai"}


def test_summarize_climate_yield_findings():
    summary = summarize_climate_yield_findings()
    assert summary["yield_growth"]["maize"]["growth_pct"] > 90.0
    assert summary["yield_growth"]["wheat"]["growth_pct"] > 100.0
    assert summary["climate_and_yield_extremes"]["maize"]["driest_year"] == 1997
    assert summary["climate_and_yield_extremes"]["wheat"]["wettest_year"] == 2020


def test_run_analysis_pipeline_writes_csv_parquet_and_figures():
    summary = run_analysis_pipeline()
    assert "figures" in summary
    for path in (AGROZONE_TRENDS_PATH, DISTRICT_VULNERABILITY_PATH):
        csv_path = csv_path_for(path)
        assert csv_path.exists()
        assert path.exists()
        assert len(pd.read_csv(csv_path)) == len(pd.read_parquet(path))

    assert NATIONAL_ANOMALIES_FIGURE.exists()
    assert AGROZONE_HEAT_FIGURE.exists()
    assert MAP_FIGURE_PATH.exists()
