"""Paths and climate-season definitions for the Nepal crop analytics pipeline."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = DATA_DIR / "figures"

RAW_CLIMATE_DIR = RAW_DIR / "climate"
RAW_YIELDS_DIR = RAW_DIR / "yields"
RAW_GIS_DIR = RAW_DIR / "gis"

DAILY_CSV_PATH = RAW_CLIMATE_DIR / "climate_daily.csv"
YIELD_PATH = RAW_YIELDS_DIR / "faostat_nepal_maize_wheat_yield.csv"
COORDS_PATH = RAW_GIS_DIR / "district_coords.csv"
BOUNDARY_PATH = RAW_GIS_DIR / "nepal_districts.geojson"

DAILY_PARQUET_PATH = PROCESSED_DIR / "climate_daily.parquet"
DISTRICTS_PATH = PROCESSED_DIR / "districts.parquet"
DISTRICT_SEASON_PATH = PROCESSED_DIR / "district_season.parquet"
AGROZONE_SEASON_PATH = PROCESSED_DIR / "agrozone_season.parquet"
NATIONAL_SEASON_PATH = PROCESSED_DIR / "national_season.parquet"
CLIMATOLOGY_PATH = PROCESSED_DIR / "climatology_baseline.parquet"
CROP_YIELDS_PATH = PROCESSED_DIR / "crop_yields.parquet"
ETL_QC_PATH = PROCESSED_DIR / "etl_qc.json"

ECONOMETRIC_RESULTS_PATH = PROCESSED_DIR / "econometric_results.parquet"
YIELD_DETRENDING_PATH = PROCESSED_DIR / "yield_detrending.parquet"
ML_METRICS_PATH = PROCESSED_DIR / "ml_evaluation_metrics.parquet"
YIELD_PREDICTIONS_PATH = PROCESSED_DIR / "yield_predictions.parquet"
SHAP_ATTRIBUTIONS_PATH = PROCESSED_DIR / "shap_attributions.parquet"
AGROZONE_TRENDS_PATH = PROCESSED_DIR / "agrozone_climate_trends.parquet"
DISTRICT_VULNERABILITY_PATH = PROCESSED_DIR / "district_vulnerability.parquet"


def csv_path_for(parquet_path: Path) -> Path:
    """Return the companion CSV path for a processed Parquet table."""
    return Path(parquet_path).with_suffix(".csv")

NATIONAL_ANOMALIES_FIGURE = FIGURES_DIR / "national_climate_anomalies.png"
AGROZONE_HEAT_FIGURE = FIGURES_DIR / "agrozone_heat_days.png"
MAP_FIGURE_PATH = FIGURES_DIR / "nepal_districts_new_map.png"
ECONOMETRIC_FIGURE_PATH = FIGURES_DIR / "econometric_detrending_maize_wheat.png"
ML_COMPARISON_FIGURE_PATH = FIGURES_DIR / "ml_model_comparison.png"
SHAP_FIGURE_PATH = FIGURES_DIR / "shap_feature_importance.png"

# A day counts as dry when precipitation is below 1 mm. That treats trace
# amounts as dry and matches the dry-day definition used for the anomaly series.
DRY_DAY_MM = 1.0

# WMO-style climatological normal. Z-scores use this fixed window, not a
# trailing window that would change the reference for every harvest year.
BASELINE_START = 1991
BASELINE_END = 2020

HARVEST_YEAR_MIN = 1981
HARVEST_YEAR_MAX = 2023

# Seasonal means and counts are only standardized when the district (or the
# aggregate) has a complete crop window. Fewer than two baseline years cannot
# produce a sample standard deviation.
MIN_BASELINE_YEARS = 2

ZSCORE_VARIABLES = (
    "rain_mm",
    "tmax_c",
    "tmin_c",
    "tmean_c",
    "dry_days",
    "heavy_rain_days",
    "heat_days",
)

# Maize is the monsoon window of the harvest year: 1 June–30 September (122 days).
# Wheat crosses the new year: 1 November of the previous year through 31 March
# of the harvest year (151 days, or 152 in a leap year).
# Heavy-rain and heat thresholds differ by crop because the two seasons sit in
# different parts of the Nepal climate distribution. Monsoon extremes are
# ETCCDI R50mm days. Winter daily totals rarely reach 50 mm, so wheat uses
# R20mm. Heat-stress days use daily maximum temperature.
CROPS: dict[str, dict] = {
    "maize": {
        "label": "Maize",
        "months": (6, 7, 8, 9),
        "spans_new_year": False,
        "heavy_rain_mm": 50.0,
        "heat_tmax_c": 35.0,
        "yield_item": "Maize (corn)",
    },
    "wheat": {
        "label": "Wheat",
        "months": (11, 12, 1, 2, 3),
        "spans_new_year": True,
        "heavy_rain_mm": 20.0,
        "heat_tmax_c": 30.0,
        "yield_item": "Wheat",
    },
}
