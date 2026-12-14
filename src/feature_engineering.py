"""Crop-season aggregation and 1991–2020 climate z-scores.

National and agro-zone series are unweighted means of districts that have a
complete season. Z-scores at each level use that level's own 1991–2020 mean
and sample standard deviation. A national z-score is not the average of
district z-scores.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import (
    BASELINE_END,
    BASELINE_START,
    CROPS,
    DRY_DAY_MM,
    HARVEST_YEAR_MAX,
    HARVEST_YEAR_MIN,
    MIN_BASELINE_YEARS,
    ZSCORE_VARIABLES,
)
from src.data_loader import _sql_string, connect

SEASON_VALUE_COLUMNS = (
    "rain_mm",
    "tmax_c",
    "tmin_c",
    "tmean_c",
    "dry_days",
    "heavy_rain_days",
    "heat_days",
)


def expected_season_days(crop: str, harvest_year: int) -> int:
    """Calendar length of one crop window.

    Maize is 1 June–30 September and is always 122 days. Wheat is 1 November
    of the previous year through 31 March and picks up 29 February in a leap
    harvest year.
    """
    if crop not in CROPS:
        raise ValueError(f"Unknown crop: {crop}")
    if crop == "maize":
        start = date(harvest_year, 6, 1)
        end = date(harvest_year, 9, 30)
    else:
        start = date(harvest_year - 1, 11, 1)
        end = date(harvest_year, 3, 31)
    return (end - start).days + 1


def _harvest_year_sql(crop: str) -> str:
    if CROPS[crop]["spans_new_year"]:
        # November and December belong to the next harvest year.
        return "CASE WHEN month(date) >= 11 THEN year(date) + 1 ELSE year(date) END"
    return "year(date)"


def _season_sql(parquet_sql: str, crop: str) -> str:
    meta = CROPS[crop]
    months = ", ".join(str(month) for month in meta["months"])
    year_expr = _harvest_year_sql(crop)
    heavy = float(meta["heavy_rain_mm"])
    heat = float(meta["heat_tmax_c"])
    return f"""
        SELECT
            district_id,
            any_value(district) AS district,
            any_value(province) AS province,
            any_value(agro_zone) AS agro_zone,
            any_value(latitude) AS latitude,
            any_value(longitude) AS longitude,
            any_value(elevation_m) AS elevation_m,
            {year_expr} AS year,
            '{crop}' AS crop,
            sum(precip_mm) AS rain_mm,
            avg(tmax_c) AS tmax_c,
            avg(tmin_c) AS tmin_c,
            avg((tmax_c + tmin_c) / 2.0) AS tmean_c,
            sum(CASE WHEN precip_mm < {DRY_DAY_MM} THEN 1 ELSE 0 END)::INTEGER AS dry_days,
            sum(CASE WHEN precip_mm >= {heavy} THEN 1 ELSE 0 END)::INTEGER AS heavy_rain_days,
            sum(CASE WHEN tmax_c >= {heat} THEN 1 ELSE 0 END)::INTEGER AS heat_days,
            count(*)::INTEGER AS n_days
        FROM read_parquet('{parquet_sql}')
        WHERE month(date) IN ({months})
        GROUP BY district_id, {year_expr}
    """


def build_district_seasons(
    parquet_path: Path,
    year_min: int = HARVEST_YEAR_MIN,
    year_max: int = HARVEST_YEAR_MAX,
) -> pd.DataFrame:
    """Aggregate daily climate into one row per district, crop, and harvest year."""
    parquet_sql = _sql_string(parquet_path)
    union = " UNION ALL ".join(_season_sql(parquet_sql, crop) for crop in CROPS)
    con = connect()
    try:
        seasons = con.execute(
            f"""
            SELECT * FROM ({union})
            WHERE year BETWEEN {int(year_min)} AND {int(year_max)}
            ORDER BY district_id, crop, year
            """
        ).fetchdf()
    finally:
        con.close()

    seasons["year"] = seasons["year"].astype(int)
    seasons = _attach_completeness(seasons)
    seasons = _attach_thresholds(seasons)
    return _order_season_columns(seasons)


def _attach_completeness(seasons: pd.DataFrame) -> pd.DataFrame:
    out = seasons.copy()
    expected = [
        expected_season_days(crop, int(year))
        for crop, year in zip(out["crop"].tolist(), out["year"].tolist())
    ]
    out["expected_days"] = expected
    out["complete"] = (out["n_days"] == out["expected_days"]).astype(int)
    return out


def _attach_thresholds(seasons: pd.DataFrame) -> pd.DataFrame:
    out = seasons.copy()
    out["heavy_rain_threshold_mm"] = out["crop"].map(lambda crop: CROPS[crop]["heavy_rain_mm"])
    out["heat_threshold_c"] = out["crop"].map(lambda crop: CROPS[crop]["heat_tmax_c"])
    return out


def _order_season_columns(seasons: pd.DataFrame) -> pd.DataFrame:
    leading = [
        "district_id",
        "district",
        "province",
        "agro_zone",
        "latitude",
        "longitude",
        "elevation_m",
        "crop",
        "year",
        "n_days",
        "expected_days",
        "complete",
        "heavy_rain_threshold_mm",
        "heat_threshold_c",
        *SEASON_VALUE_COLUMNS,
    ]
    z_columns = [f"{column}_z" for column in ZSCORE_VARIABLES if f"{column}_z" in seasons.columns]
    ordered = [column for column in leading + z_columns if column in seasons.columns]
    extra = [column for column in seasons.columns if column not in ordered]
    return seasons.loc[:, ordered + extra].reset_index(drop=True)


def climatology(
    frame: pd.DataFrame,
    group_cols: list[str],
    level: str,
) -> pd.DataFrame:
    """Mean and sample standard deviation over complete baseline seasons."""
    base = frame.loc[
        frame["complete"].eq(1) & frame["year"].between(BASELINE_START, BASELINE_END)
    ].copy()
    rows: list[dict] = []
    if base.empty:
        return pd.DataFrame(
            columns=[
                "level",
                *group_cols,
                "variable",
                "baseline_start",
                "baseline_end",
                "n_years",
                "baseline_mean",
                "baseline_std",
            ]
        )

    for keys, part in base.groupby(group_cols, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = dict(zip(group_cols, keys))
        for variable in ZSCORE_VARIABLES:
            values = part[variable].dropna()
            rows.append(
                {
                    "level": level,
                    **key_map,
                    "variable": variable,
                    "baseline_start": BASELINE_START,
                    "baseline_end": BASELINE_END,
                    "n_years": int(values.shape[0]),
                    "baseline_mean": float(values.mean()) if len(values) else np.nan,
                    "baseline_std": float(values.std(ddof=1)) if len(values) >= 2 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def apply_zscores(
    frame: pd.DataFrame,
    baseline: pd.DataFrame,
    group_cols: list[str],
) -> pd.DataFrame:
    """Attach z-scores. Incomplete seasons stay missing so partial windows are not scored."""
    out = frame.copy()
    for variable in ZSCORE_VARIABLES:
        stats = baseline.loc[
            baseline["variable"].eq(variable),
            group_cols + ["baseline_mean", "baseline_std", "n_years"],
        ].rename(columns={"baseline_mean": "_mean", "baseline_std": "_std", "n_years": "_n"})
        merged = out[group_cols].merge(stats, on=group_cols, how="left")
        if len(merged) != len(out):
            raise ValueError(f"Z-score join for {variable} changed the row count")
        std = merged["_std"].to_numpy(dtype=float)
        n_years = merged["_n"].to_numpy(dtype=float)
        valid = (
            out["complete"].to_numpy() == 1
        ) & np.isfinite(std) & (std > 0) & (n_years >= MIN_BASELINE_YEARS)
        z = np.full(len(out), np.nan)
        z[valid] = (
            out[variable].to_numpy(dtype=float)[valid] - merged["_mean"].to_numpy(dtype=float)[valid]
        ) / std[valid]
        out[f"{variable}_z"] = z
    return out


def add_district_zscores(seasons: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = climatology(seasons, ["district_id", "crop"], level="district")
    scored = apply_zscores(seasons, baseline, ["district_id", "crop"])
    return _order_season_columns(scored), baseline


def aggregate_complete(
    seasons: pd.DataFrame,
    group_cols: list[str],
) -> pd.DataFrame:
    """Unweighted mean of complete district seasons."""
    complete = seasons.loc[seasons["complete"].eq(1)].copy()
    means = complete.groupby(group_cols, as_index=False)[list(SEASON_VALUE_COLUMNS)].mean()
    counts = (
        complete.groupby(group_cols, as_index=False)["district_id"]
        .nunique()
        .rename(columns={"district_id": "n_districts"})
    )
    out = means.merge(counts, on=group_cols, how="left")
    # The aggregate exists only for harvest years with at least one complete
    # district season, so it is eligible for a z-score.
    out["complete"] = 1
    if "year" in out.columns:
        out["expected_days"] = [
            expected_season_days(crop, int(year))
            for crop, year in zip(out["crop"].tolist(), out["year"].tolist())
        ]
    thresholds = (
        seasons.groupby("crop", as_index=False)[["heavy_rain_threshold_mm", "heat_threshold_c"]].first()
    )
    out = out.merge(thresholds, on="crop", how="left")
    return out


def build_national_seasons(seasons: pd.DataFrame, yields: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    national = aggregate_complete(seasons, ["crop", "year"])
    baseline = climatology(national, ["crop"], level="national")
    national = apply_zscores(national, baseline, ["crop"])
    national = national.merge(yields, on=["crop", "year"], how="left")
    national = national.sort_values(["crop", "year"]).reset_index(drop=True)
    return national, baseline


def build_agrozone_seasons(seasons: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    zones = aggregate_complete(seasons, ["agro_zone", "crop", "year"])
    baseline = climatology(zones, ["agro_zone", "crop"], level="agro_zone")
    zones = apply_zscores(zones, baseline, ["agro_zone", "crop"])
    zones = zones.sort_values(["agro_zone", "crop", "year"]).reset_index(drop=True)
    return zones, baseline
