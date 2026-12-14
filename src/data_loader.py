"""Load NASA POWER daily climate, FAOSTAT yields, and district boundaries.

Daily climate is cached as Parquet. Season aggregation reads that cache
through DuckDB so the 1.2 million district-days are not pulled into pandas.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import (
    BOUNDARY_PATH,
    COORDS_PATH,
    CROPS,
    DAILY_CSV_PATH,
    DAILY_PARQUET_PATH,
    FIGURES_DIR,
    HARVEST_YEAR_MAX,
    HARVEST_YEAR_MIN,
    PROCESSED_DIR,
    YIELD_PATH,
    csv_path_for,
)

PARQUET_COMPRESSION = "zstd"
ROUND_1 = {"rain_mm"}
ROUND_2 = {
    "tmax_c",
    "tmin_c",
    "tmean_c",
    "latitude",
    "longitude",
    "elevation_m",
    "yield_kg_ha",
    "heavy_rain_threshold_mm",
    "heat_threshold_c",
}
ROUND_2_IF_FLOAT = {"dry_days", "heavy_rain_days", "heat_days"}
ROUND_4 = {"baseline_mean", "baseline_std"}


def _sql_string(path: Path) -> str:
    return str(path).replace("'", "''")


def connect() -> duckdb.DuckDBPyConnection:
    """Return an in-memory DuckDB connection."""
    return duckdb.connect()


def materialize_daily_parquet(
    csv_path: Path = DAILY_CSV_PATH,
    parquet_path: Path = DAILY_PARQUET_PATH,
    force: bool = False,
) -> Path:
    """Convert the daily climate CSV to a ZSTD Parquet file.

    The Parquet file is reused when it is newer than the CSV. Pass force=True
    after the source file is replaced in place with the same timestamp.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Daily climate CSV not found: {csv_path}")

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    if (
        not force
        and parquet_path.exists()
        and parquet_path.stat().st_mtime >= csv_path.stat().st_mtime
    ):
        return parquet_path

    if parquet_path.exists():
        parquet_path.unlink()

    csv_sql = _sql_string(csv_path)
    parquet_sql = _sql_string(parquet_path)
    con = connect()
    try:
        con.execute(
            f"""
            COPY (
                SELECT
                    district_id::VARCHAR AS district_id,
                    district::VARCHAR AS district,
                    province::VARCHAR AS province,
                    agro_zone::VARCHAR AS agro_zone,
                    latitude::DOUBLE AS latitude,
                    longitude::DOUBLE AS longitude,
                    elevation_m::DOUBLE AS elevation_m,
                    CAST(date AS DATE) AS date,
                    tmax_c::DOUBLE AS tmax_c,
                    tmin_c::DOUBLE AS tmin_c,
                    precip_mm::DOUBLE AS precip_mm
                FROM read_csv_auto('{csv_sql}', header = true)
            ) TO '{parquet_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
    finally:
        con.close()
    return parquet_path


def profile_daily(parquet_path: Path = DAILY_PARQUET_PATH) -> dict:
    """Summarize the daily climate cache without loading it into pandas."""
    parquet_sql = _sql_string(parquet_path)
    con = connect()
    try:
        row = con.execute(
            f"""
            WITH daily AS (
                SELECT * FROM read_parquet('{parquet_sql}')
            ),
            dupes AS (
                SELECT district_id, date
                FROM daily
                GROUP BY 1, 2
                HAVING count(*) > 1
            ),
            split_attrs AS (
                SELECT district_id
                FROM daily
                GROUP BY district_id
                HAVING count(DISTINCT agro_zone) > 1
                    OR count(DISTINCT district) > 1
                    OR count(DISTINCT province) > 1
            )
            SELECT
                (SELECT count(*) FROM daily) AS n_rows,
                (SELECT count(DISTINCT district_id) FROM daily) AS n_districts,
                (SELECT min(date) FROM daily) AS date_min,
                (SELECT max(date) FROM daily) AS date_max,
                (SELECT sum(tmax_c IS NULL)::BIGINT FROM daily) AS null_tmax,
                (SELECT sum(tmin_c IS NULL)::BIGINT FROM daily) AS null_tmin,
                (SELECT sum(precip_mm IS NULL)::BIGINT FROM daily) AS null_precip,
                (SELECT count(*) FROM dupes) AS duplicate_district_dates,
                (SELECT count(*) FROM split_attrs) AS districts_with_mixed_attributes
            """
        ).fetchone()
    finally:
        con.close()

    keys = (
        "n_rows",
        "n_districts",
        "date_min",
        "date_max",
        "null_tmax",
        "null_tmin",
        "null_precip",
        "duplicate_district_dates",
        "districts_with_mixed_attributes",
    )
    profile = dict(zip(keys, row))
    profile["date_min"] = str(profile["date_min"])
    profile["date_max"] = str(profile["date_max"])
    return profile


def load_district_dimension(parquet_path: Path = DAILY_PARQUET_PATH) -> pd.DataFrame:
    """One row per district, taken from the daily climate file."""
    parquet_sql = _sql_string(parquet_path)
    con = connect()
    try:
        frame = con.execute(
            f"""
            SELECT
                district_id,
                any_value(district) AS district,
                any_value(province) AS province,
                any_value(agro_zone) AS agro_zone,
                any_value(latitude) AS latitude,
                any_value(longitude) AS longitude,
                any_value(elevation_m) AS elevation_m,
                count(*)::INTEGER AS n_daily_rows,
                min(date) AS first_date,
                max(date) AS last_date
            FROM read_parquet('{parquet_sql}')
            GROUP BY district_id
            ORDER BY district_id
            """
        ).fetchdf()
    finally:
        con.close()
    frame["first_date"] = pd.to_datetime(frame["first_date"]).dt.date.astype(str)
    frame["last_date"] = pd.to_datetime(frame["last_date"]).dt.date.astype(str)
    return frame


def load_coords(path: Path = COORDS_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    expected = {"district_id", "district", "province", "agro_zone", "latitude", "longitude"}
    missing = expected.difference(frame.columns)
    if missing:
        raise ValueError(f"District coordinate file is missing columns: {sorted(missing)}")
    return frame


def load_boundary_ids(path: Path = BOUNDARY_PATH) -> set[str]:
    """District ids stored on nepal_districts.geojson features."""
    payload = json.loads(path.read_text())
    if payload.get("type") != "FeatureCollection":
        raise ValueError(f"Expected a FeatureCollection: {path}")
    ids = set()
    for feature in payload["features"]:
        district_id = feature.get("properties", {}).get("district_id")
        if not district_id:
            raise ValueError("A boundary feature is missing properties.district_id")
        ids.add(district_id)
    return ids


def load_yields(
    path: Path = YIELD_PATH,
    year_min: int = HARVEST_YEAR_MIN,
    year_max: int = HARVEST_YEAR_MAX,
) -> pd.DataFrame:
    """FAOSTAT national yield (kg/ha) for maize and wheat harvest years."""
    raw = pd.read_csv(path)
    item_to_crop = {meta["yield_item"]: crop for crop, meta in CROPS.items()}
    frame = raw.loc[raw["Element"].eq("Yield") & raw["Item"].isin(item_to_crop)].copy()
    found_items = set(frame["Item"].unique())
    missing_items = set(item_to_crop).difference(found_items)
    if missing_items:
        raise ValueError(f"FAOSTAT file is missing yield series: {sorted(missing_items)}")

    frame["crop"] = frame["Item"].map(item_to_crop)
    frame["year"] = frame["year"].astype(int)
    frame["yield_kg_ha"] = frame["value"].astype(float)
    frame = frame.loc[frame["year"].between(year_min, year_max), ["crop", "year", "yield_kg_ha"]]
    frame = frame.drop_duplicates(["crop", "year"]).sort_values(["crop", "year"])
    return frame.reset_index(drop=True)


def assert_same_ids(left_name: str, left: set[str], right_name: str, right: set[str]) -> None:
    if left != right:
        missing = sorted(left.difference(right))
        extra = sorted(right.difference(left))
        raise ValueError(
            f"{left_name} and {right_name} district ids differ. "
            f"Only in {left_name}: {missing[:8]}. Only in {right_name}: {extra[:8]}."
        )


def processed_dir() -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return PROCESSED_DIR


def tidy_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Round floats and reset the index so Parquet files stay compact and stable."""
    out = frame.copy()
    for column in out.columns:
        if column.endswith("_z"):
            out[column] = out[column].round(3)
        elif column in ROUND_1:
            out[column] = out[column].round(1)
        elif column in ROUND_2:
            out[column] = out[column].round(2)
        elif column in ROUND_4:
            out[column] = out[column].round(4)
        elif column in ROUND_2_IF_FLOAT and pd.api.types.is_float_dtype(out[column]):
            out[column] = out[column].round(2)
    return out.reset_index(drop=True)


def _arrow_table(frame: pd.DataFrame) -> pa.Table:
    table = pa.Table.from_pandas(tidy_table(frame), preserve_index=False)
    fields = []
    for field in table.schema:
        if pa.types.is_large_string(field.type):
            fields.append(field.with_type(pa.string()))
        elif pa.types.is_int64(field.type):
            fields.append(field.with_type(pa.int32()))
        else:
            fields.append(field)
    return table.cast(pa.schema(fields))


def write_csv(frame: pd.DataFrame, path: Path) -> Path:
    """Write a tidied DataFrame to a UTF-8 CSV file with no unnamed index column."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tidy_table(frame).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return path


def convert_csv_to_parquet(
    csv_path: Path,
    parquet_path: Path | None = None,
    dtypes: dict[str, Any] | None = None,
) -> Path:
    """Convert a CSV file into a typed ZSTD Parquet file."""
    csv_path = Path(csv_path)
    parquet_path = Path(parquet_path) if parquet_path is not None else csv_path.with_suffix(".parquet")
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    read_kwargs: dict[str, Any] = {}
    if dtypes:
        read_kwargs["dtype"] = dtypes
    frame = pd.read_csv(csv_path, **read_kwargs)
    pq.write_table(
        _arrow_table(frame),
        parquet_path,
        compression=PARQUET_COMPRESSION,
        coerce_timestamps="ms",
    )
    return parquet_path


def write_csv_and_parquet(
    frame: pd.DataFrame,
    parquet_path: Path,
    csv_path: Path | None = None,
) -> tuple[Path, Path]:
    """Persist a tidied table as a proper CSV first, then convert it to ZSTD Parquet."""
    parquet_path = Path(parquet_path)
    target_csv = Path(csv_path) if csv_path is not None else csv_path_for(parquet_path)
    tidied = tidy_table(frame)
    write_csv(tidied, target_csv)
    dtypes = {
        col: "string" if pd.api.types.is_string_dtype(dtype) or dtype == object else dtype
        for col, dtype in tidied.dtypes.items()
        if not pd.api.types.is_datetime64_any_dtype(dtype)
    }
    convert_csv_to_parquet(target_csv, parquet_path, dtypes=dtypes)
    return target_csv, parquet_path


def write_parquet(frame: pd.DataFrame, path: Path) -> Path:
    """Write a proper CSV copy and convert it to a typed ZSTD Parquet file."""
    _, parquet_path = write_csv_and_parquet(frame, path)
    return parquet_path


def read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path, engine="pyarrow")
