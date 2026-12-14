"""Unified End-to-End Analytics Pipeline.

Executes spatial data ETL, climatology baselines, proper CSV export with
CSV-to-Parquet conversion, econometric yield detrending, ML forecasting,
and SHAP explainability.

Run from the repository root:

    python -m src.pipeline
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.analysis import run_analysis_pipeline
from src.config import (
    AGROZONE_SEASON_PATH,
    AGROZONE_TRENDS_PATH,
    BASELINE_END,
    BASELINE_START,
    CLIMATOLOGY_PATH,
    CROP_YIELDS_PATH,
    DISTRICT_SEASON_PATH,
    DISTRICT_VULNERABILITY_PATH,
    DISTRICTS_PATH,
    ETL_QC_PATH,
    NATIONAL_SEASON_PATH,
    PROJECT_ROOT,
    csv_path_for,
)
from src.model_evaluator import run_modeling_pipeline
from src.data_loader import (
    assert_same_ids,
    load_boundary_ids,
    load_coords,
    load_district_dimension,
    load_yields,
    materialize_daily_parquet,
    processed_dir,
    profile_daily,
    write_parquet,
)
from src.feature_engineering import (
    add_district_zscores,
    build_agrozone_seasons,
    build_district_seasons,
    build_national_seasons,
)

HIGHLIGHT_VARIABLES = ("rain_mm", "tmax_c", "tmean_c", "dry_days", "heavy_rain_days", "heat_days")


def _rel(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT))


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (pd.Timestamp,)):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            return value
    return value


def _coverage(frame: pd.DataFrame) -> dict:
    coverage = {}
    for crop, part in frame.groupby("crop"):
        coverage[crop] = {
            "years": int(part["year"].nunique()),
            "year_min": int(part["year"].min()) if len(part) else None,
            "year_max": int(part["year"].max()) if len(part) else None,
            "min_districts": int(part["n_districts"].min()) if len(part) else None,
            "max_districts": int(part["n_districts"].max()) if len(part) else None,
            "years_with_all_districts": int((part["n_districts"] == 77).sum()),
        }
    return coverage


def run(force_parquet: bool = False, run_models: bool = True) -> dict:
    """Execute unified pipeline: CSV export, Parquet conversion, baselines, and ML modeling."""
    processed_dir()
    parquet_path = materialize_daily_parquet(force=force_parquet)
    profile = profile_daily(parquet_path)
    districts = load_district_dimension(parquet_path)
    coords = load_coords()
    boundary_ids = load_boundary_ids()

    climate_ids = set(districts["district_id"])
    assert_same_ids("climate", climate_ids, "coordinates", set(coords["district_id"]))
    assert_same_ids("climate", climate_ids, "boundaries", boundary_ids)
    if profile["n_districts"] != 77 or len(districts) != 77:
        raise ValueError(f"Expected 77 districts, found {profile['n_districts']}")
    if profile["duplicate_district_dates"]:
        raise ValueError(
            f"Daily climate has {profile['duplicate_district_dates']} duplicated district-dates"
        )
    if profile["districts_with_mixed_attributes"]:
        raise ValueError("At least one district has more than one name, province, or agro-zone")

    seasons = build_district_seasons(parquet_path)
    seasons, district_baseline = add_district_zscores(seasons)
    yields = load_yields()
    national, national_baseline = build_national_seasons(seasons, yields)
    zones, zone_baseline = build_agrozone_seasons(seasons)
    baseline = pd.concat(
        [district_baseline, zone_baseline, national_baseline],
        ignore_index=True,
    )

    duplicates = int(seasons.duplicated(["district_id", "crop", "year"]).sum())
    if duplicates:
        raise ValueError(f"Season panel has {duplicates} duplicated district-crop-years")

    write_parquet(districts, DISTRICTS_PATH)
    write_parquet(seasons, DISTRICT_SEASON_PATH)
    write_parquet(national, NATIONAL_SEASON_PATH)
    write_parquet(zones, AGROZONE_SEASON_PATH)
    write_parquet(baseline, CLIMATOLOGY_PATH)
    write_parquet(yields, CROP_YIELDS_PATH)

    wheat_1981 = seasons.loc[seasons["crop"].eq("wheat") & seasons["year"].eq(1981)]
    highlights = zone_baseline.loc[
        zone_baseline["variable"].isin(HIGHLIGHT_VARIABLES),
        ["agro_zone", "crop", "variable", "n_years", "baseline_mean", "baseline_std"],
    ].sort_values(["crop", "variable", "agro_zone"])

    qc = {
        "daily": profile,
        "n_districts": int(len(districts)),
        "boundary_features": len(boundary_ids),
        "district_season_rows": int(len(seasons)),
        "complete_district_seasons": {
            crop: int(part["complete"].sum()) for crop, part in seasons.groupby("crop")
        },
        "wheat_1981_complete_districts": int(wheat_1981["complete"].sum()) if len(wheat_1981) else 0,
        "national_coverage": _coverage(national),
        "agrozone_baseline": highlights.round(3).to_dict(orient="records"),
        "outputs": {
            "daily_parquet": _rel(parquet_path),
            "districts_csv": _rel(csv_path_for(DISTRICTS_PATH)),
            "districts": _rel(DISTRICTS_PATH),
            "district_season_csv": _rel(csv_path_for(DISTRICT_SEASON_PATH)),
            "district_season": _rel(DISTRICT_SEASON_PATH),
            "national_season_csv": _rel(csv_path_for(NATIONAL_SEASON_PATH)),
            "national_season": _rel(NATIONAL_SEASON_PATH),
            "agrozone_season_csv": _rel(csv_path_for(AGROZONE_SEASON_PATH)),
            "agrozone_season": _rel(AGROZONE_SEASON_PATH),
            "climatology_baseline_csv": _rel(csv_path_for(CLIMATOLOGY_PATH)),
            "climatology_baseline": _rel(CLIMATOLOGY_PATH),
            "crop_yields_csv": _rel(csv_path_for(CROP_YIELDS_PATH)),
            "crop_yields": _rel(CROP_YIELDS_PATH),
        },
        "baseline_window": [BASELINE_START, BASELINE_END],
    }
    if profile["date_min"] >= "1981-01-01" and qc["wheat_1981_complete_districts"] != 0:
        raise ValueError("Wheat harvest year 1981 should be incomplete: November 1980 is outside the file")

    # Baseline z-scores are centered by construction. A large mean means the
    # complete-season filter or the baseline window was applied inconsistently.
    baseline_z = national.loc[national["year"].between(BASELINE_START, BASELINE_END), "rain_mm_z"]
    qc["national_baseline_rain_z_mean"] = float(baseline_z.mean())
    if abs(qc["national_baseline_rain_z_mean"]) > 1e-8:
        raise ValueError("National rainfall z-scores are not centered on the 1991–2020 baseline")

    if run_models:
        model_summary = run_modeling_pipeline()
        qc["models"] = model_summary
        analysis_summary = run_analysis_pipeline()
        qc["analysis"] = analysis_summary
        qc["outputs"]["agrozone_climate_trends_csv"] = _rel(csv_path_for(AGROZONE_TRENDS_PATH))
        qc["outputs"]["agrozone_climate_trends"] = _rel(AGROZONE_TRENDS_PATH)
        qc["outputs"]["district_vulnerability_csv"] = _rel(csv_path_for(DISTRICT_VULNERABILITY_PATH))
        qc["outputs"]["district_vulnerability"] = _rel(DISTRICT_VULNERABILITY_PATH)

    ETL_QC_PATH.write_text(json.dumps(_jsonable(qc), indent=2) + "\n")
    return qc


def main() -> None:
    print("=" * 72)
    print("Nepal Climate-Crop Analytics: Unified End-to-End Pipeline")
    print("=" * 72)
    qc = run(run_models=True)
    daily = qc["daily"]
    print(f"\n[1/3] Spatial ETL & Data Ingestion:")
    print(f"  • Daily climate observations: {daily['n_rows']:,} across {daily['n_districts']} districts ({daily['date_min']} to {daily['date_max']})")
    print(f"  • District-season rows: {qc['district_season_rows']:,}")
    print(f"  • Complete seasons: {qc['complete_district_seasons']}")
    print(f"  • CSV & Parquet outputs exported to: data/processed/")

    if "models" in qc and qc["models"]:
        m = qc["models"]
        print(f"\n[2/3] Econometric Modeling (Newey–West HAC OLS):")
        for crop, stats in m["econometric"].items():
            print(f"  • {crop.capitalize():6}: R² = {stats['r_squared']:.3f} | Tech Trend = +{stats['tech_trend_coef']:.1f} kg/ha/yr (p = {stats['tech_trend_pval']:.4f})")

        print(f"\n[3/3] Machine Learning Forecasting & SHAP Attribution:")
        for crop, rmses in m["ml_holdout_rmse"].items():
            print(f"  • {crop.capitalize():6} Holdout Test RMSE (2018–2023):", " | ".join(f"{k}: {v:.1f}" for k, v in rmses.items()))
        for crop, feats in m["top_shap_features"].items():
            print(f"  • {crop.capitalize():6} Top SHAP Sensitivity Drivers: {', '.join(feats)}")
        print(f"\nGenerated Analytical Figures:")
        all_figs = list(m["figures"]) + list(qc.get("analysis", {}).get("figures", []))
        for fig in all_figs:
            print(f"  • {fig}")

    print("\n" + "=" * 72)
    print("Unified pipeline completed successfully! Ready to launch Web GIS Portal:")
    print("  streamlit run app/app.py")
    print("=" * 72)


if __name__ == "__main__":
    main()
