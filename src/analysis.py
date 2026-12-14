"""Agro-ecological climate trend analysis, district vulnerability scoring, and GIS/climate plots.

Produces structured CSV + Parquet analytical tables and reproducible climate/GIS figures
from the processed seasonal datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    AGROZONE_HEAT_FIGURE,
    AGROZONE_SEASON_PATH,
    AGROZONE_TRENDS_PATH,
    BASELINE_END,
    BASELINE_START,
    BOUNDARY_PATH,
    CLIMATOLOGY_PATH,
    DISTRICT_SEASON_PATH,
    DISTRICT_VULNERABILITY_PATH,
    FIGURES_DIR,
    MAP_FIGURE_PATH,
    NATIONAL_ANOMALIES_FIGURE,
    NATIONAL_SEASON_PATH,
    PROCESSED_DIR,
    PROJECT_ROOT,
    YIELD_DETRENDING_PATH,
)
from src.data_loader import read_parquet, write_parquet

TREND_VARIABLES = ("tmean_c", "tmax_c", "rain_mm", "dry_days", "heat_days")


def _min_max_scale(series: pd.Series) -> pd.Series:
    span = float(series.max() - series.min())
    if span == 0.0 or not np.isfinite(span):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - float(series.min())) / span


def compute_agrozone_climate_trends(
    agro_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Estimate linear decadal climate trends (1981/82–2023) by crop and agro-ecological zone."""
    if agro_df is None:
        agro_df = read_parquet(AGROZONE_SEASON_PATH)

    rows: list[dict[str, Any]] = []
    for crop in ("maize", "wheat"):
        for zone in ("Terai", "Hill", "Mountain"):
            sub = agro_df[(agro_df["crop"] == crop) & (agro_df["agro_zone"] == zone)].sort_values("year")
            if len(sub) < 3:
                continue
            years = sub["year"].to_numpy(dtype=float)
            for variable in TREND_VARIABLES:
                vals = sub[variable].to_numpy(dtype=float)
                reg = stats.linregress(years, vals)
                rows.append(
                    {
                        "crop": crop,
                        "agro_zone": zone,
                        "variable": variable,
                        "year_start": int(years.min()),
                        "year_end": int(years.max()),
                        "n_years": int(len(sub)),
                        "slope_per_decade": round(float(reg.slope * 10.0), 4),
                        "std_err_per_decade": round(float(reg.stderr * 10.0), 4),
                        "r_value": round(float(reg.rvalue), 4),
                        "p_value": round(float(reg.pvalue), 6),
                        "early_decade_mean": round(float(vals[:10].mean()), 2),
                        "recent_decade_mean": round(float(vals[-10:].mean()), 2),
                    }
                )
    return pd.DataFrame(rows)


def compute_district_vulnerability(
    dist_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute 77-district climate hazard metrics and composite Climate Vulnerability Index (CVI)."""
    if dist_df is None:
        dist_df = read_parquet(DISTRICT_SEASON_PATH)

    complete = dist_df[dist_df["complete"] == 1].copy()
    complete["is_severe_drought"] = (complete["dry_days_z"] >= 1.5).astype(int)
    complete["is_heat_anomaly"] = (complete["heat_days_z"] >= 1.5).astype(int)
    complete["is_rain_deficit"] = (complete["rain_mm_z"] <= -1.0).astype(int)

    grouped = (
        complete.groupby(
            ["crop", "district_id", "district", "province", "agro_zone", "elevation_m"],
            as_index=False,
        )
        .agg(
            n_complete_seasons=("year", "count"),
            mean_rain_mm=("rain_mm", "mean"),
            mean_tmean_c=("tmean_c", "mean"),
            mean_dry_days=("dry_days", "mean"),
            mean_heat_days=("heat_days", "mean"),
            max_heat_days=("heat_days", "max"),
            mean_heavy_rain_days=("heavy_rain_days", "mean"),
            drought_seasons=("is_severe_drought", "sum"),
            heat_anomaly_seasons=("is_heat_anomaly", "sum"),
            rain_deficit_seasons=("is_rain_deficit", "sum"),
        )
    )

    parts: list[pd.DataFrame] = []
    for crop, part in grouped.groupby("crop"):
        p = part.copy()
        drought_rate = p["drought_seasons"] / p["n_complete_seasons"]
        heat_score = _min_max_scale(p["mean_heat_days"])
        dry_score = _min_max_scale(p["mean_dry_days"])
        drought_freq_score = _min_max_scale(drought_rate)
        deficit_score = _min_max_scale(p["rain_deficit_seasons"] / p["n_complete_seasons"])

        # Equal-weight composite across drought frequency, dry-day exposure, rain deficit, and heat stress
        p["vulnerability_index"] = (
            0.30 * drought_freq_score
            + 0.25 * deficit_score
            + 0.25 * dry_score
            + 0.20 * heat_score
        ).round(4)
        p["vulnerability_rank"] = p["vulnerability_index"].rank(ascending=False, method="min").astype(int)
        parts.append(p.sort_values(["crop", "vulnerability_rank", "district"]))

    return pd.concat(parts, ignore_index=True)


def summarize_climate_yield_findings(
    national_df: pd.DataFrame | None = None,
    detrended_df: pd.DataFrame | None = None,
    trends_df: pd.DataFrame | None = None,
    vuln_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Build a structured analytical summary across national yields, trends, and district risks."""
    if national_df is None:
        national_df = read_parquet(NATIONAL_SEASON_PATH)
    if detrended_df is None and YIELD_DETRENDING_PATH.exists():
        detrended_df = read_parquet(YIELD_DETRENDING_PATH)
    if trends_df is None:
        trends_df = compute_agrozone_climate_trends()
    if vuln_df is None:
        vuln_df = compute_district_vulnerability()

    yield_growth: dict[str, dict[str, float]] = {}
    extremes: dict[str, dict[str, Any]] = {}
    for crop in ("maize", "wheat"):
        sub = national_df[national_df["crop"] == crop].sort_values("year")
        first, last = sub.iloc[0], sub.iloc[-1]
        pct = (float(last["yield_kg_ha"]) - float(first["yield_kg_ha"])) / float(first["yield_kg_ha"]) * 100.0
        yield_growth[crop] = {
            "year_start": int(first["year"]),
            "yield_start_kg_ha": round(float(first["yield_kg_ha"]), 1),
            "year_end": int(last["year"]),
            "yield_end_kg_ha": round(float(last["yield_kg_ha"]), 1),
            "growth_pct": round(pct, 1),
        }

        driest = sub.nlargest(1, "dry_days_z").iloc[0]
        wettest = sub.nlargest(1, "rain_mm_z").iloc[0]
        crop_ext: dict[str, Any] = {
            "driest_year": int(driest["year"]),
            "driest_dry_days_z": round(float(driest["dry_days_z"]), 2),
            "wettest_year": int(wettest["year"]),
            "wettest_rain_mm_z": round(float(wettest["rain_mm_z"]), 2),
        }
        if detrended_df is not None:
            d_sub = detrended_df[detrended_df["crop"] == crop]
            worst = d_sub.nsmallest(1, "yield_anomaly").iloc[0]
            best = d_sub.nlargest(1, "yield_anomaly").iloc[0]
            crop_ext["worst_anomaly_year"] = int(worst["year"])
            crop_ext["worst_anomaly_kg_ha"] = round(float(worst["yield_anomaly"]), 1)
            crop_ext["best_anomaly_year"] = int(best["year"])
            crop_ext["best_anomaly_kg_ha"] = round(float(best["yield_anomaly"]), 1)
        extremes[crop] = crop_ext

    sig_trends = trends_df[trends_df["p_value"] < 0.05][
        ["crop", "agro_zone", "variable", "slope_per_decade", "p_value"]
    ].to_dict(orient="records")

    top_risk = {
        crop: vuln_df[vuln_df["crop"] == crop]
        .nsmallest(5, "vulnerability_rank")[["district", "agro_zone", "vulnerability_index", "mean_heat_days", "drought_seasons"]]
        .round(3)
        .to_dict(orient="records")
        for crop in ("maize", "wheat")
    }

    return {
        "yield_growth": yield_growth,
        "climate_and_yield_extremes": extremes,
        "significant_agrozone_trends_p05": sig_trends,
        "top_vulnerable_districts": top_risk,
    }


def plot_national_anomalies(
    national_df: pd.DataFrame | None = None,
    save_path: Path = NATIONAL_ANOMALIES_FIGURE,
) -> Path:
    """Plot 1981–2023 national climate z-score trajectories for maize and wheat."""
    if national_df is None:
        national_df = read_parquet(NATIONAL_SEASON_PATH)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True)
    for ax, crop, title in zip(axes, ("maize", "wheat"), ("Maize", "Wheat")):
        sub = national_df[national_df["crop"] == crop].sort_values("year")
        ax.axhline(0.0, color="#94a3b8", linewidth=1.0)
        ax.plot(sub["year"], sub["rain_mm_z"], label="rain_mm_z", color="#1f77b4", linewidth=1.6)
        ax.plot(sub["year"], sub["tmax_c_z"], label="tmax_c_z", color="#ff7f0e", linewidth=1.6)
        ax.plot(sub["year"], sub["dry_days_z"], label="dry_days_z", color="#2ca02c", linewidth=1.6)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(f"z vs {BASELINE_START}–{BASELINE_END}")
        ax.legend(loc="upper left", ncol=3, frameon=False)

    axes[-1].set_xlabel("Harvest year")
    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_agrozone_heat_days(
    baseline_df: pd.DataFrame | None = None,
    save_path: Path = AGROZONE_HEAT_FIGURE,
) -> Path:
    """Plot 1991–2020 baseline mean extreme heat days across Terai, Hill, and Mountain zones."""
    if baseline_df is None:
        baseline_df = read_parquet(CLIMATOLOGY_PATH)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    heat = baseline_df[
        (baseline_df["level"] == "agro_zone") & (baseline_df["variable"] == "heat_days")
    ]
    zones = ["Terai", "Hill", "Mountain"]
    maize_vals = [
        float(heat[(heat["crop"] == "maize") & (heat["agro_zone"] == z)]["baseline_mean"].iloc[0])
        for z in zones
    ]
    wheat_vals = [
        float(heat[(heat["crop"] == "wheat") & (heat["agro_zone"] == z)]["baseline_mean"].iloc[0])
        for z in zones
    ]

    x = np.arange(len(zones))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar(x - width / 2, maize_vals, width, label="maize", color="#1f77b4")
    ax.bar(x + width / 2, wheat_vals, width, label="wheat", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(zones)
    ax.set_ylabel(f"Mean heat days, {BASELINE_START}–{BASELINE_END}")
    ax.set_title("Heat days stay in the Terai")
    ax.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_nepal_agrozone_map(
    boundary_path: Path = BOUNDARY_PATH,
    save_path: Path = MAP_FIGURE_PATH,
) -> Path:
    """Plot Nepal's official 77-district map colored by agro-ecological zone."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    gdf = gpd.read_file(boundary_path)
    colors = {"Terai": "#e1b12c", "Hill": "#27ae60", "Mountain": "#2980b9"}

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    for zone, color in colors.items():
        gdf[gdf["agro_zone"] == zone].plot(
            ax=ax, color=color, edgecolor="white", linewidth=0.6, label=zone
        )

    darchula = gdf[gdf["district"] == "Darchula"]
    darchula.boundary.plot(
        ax=ax, color="#e74c3c", linewidth=2.0, label="Darchula (Limpiyadhura & Lipulekh)"
    )
    ax.set_title(
        "Nepal 77 Districts — Official Administrative Boundary\n"
        "(Featuring Limpiyadhura, Lipulekh & Kalapani across Agro-Ecological Zones)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def run_analysis_pipeline() -> dict[str, Any]:
    """Compute agro-zone trends, district vulnerability rankings, and climate/GIS figures."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    trends_df = compute_agrozone_climate_trends()
    vuln_df = compute_district_vulnerability()

    write_parquet(trends_df, AGROZONE_TRENDS_PATH)
    write_parquet(vuln_df, DISTRICT_VULNERABILITY_PATH)

    p_anom = plot_national_anomalies()
    p_heat = plot_agrozone_heat_days()
    p_map = plot_nepal_agrozone_map()

    summary = summarize_climate_yield_findings(trends_df=trends_df, vuln_df=vuln_df)
    summary["figures"] = [
        str(p.resolve().relative_to(PROJECT_ROOT)) if p.resolve().is_relative_to(PROJECT_ROOT) else str(p)
        for p in (p_anom, p_heat, p_map)
    ]
    return summary


def main() -> None:
    res = run_analysis_pipeline()
    print("=== Yield Growth (1981/82–2023) ===")
    for crop, g in res["yield_growth"].items():
        print(
            f"  {crop.capitalize():6}: {g['year_start']} ({g['yield_start_kg_ha']} kg/ha) -> "
            f"{g['year_end']} ({g['yield_end_kg_ha']} kg/ha) [{g['growth_pct']:+.1f}%]"
        )
    print("\n=== Top 5 Vulnerable Districts (Maize) ===")
    for row in res["top_vulnerable_districts"]["maize"]:
        print(
            f"  {row['district']} ({row['agro_zone']}): CVI={row['vulnerability_index']:.3f}, "
            f"heat_days={row['mean_heat_days']:.1f}, droughts={row['drought_seasons']}"
        )


if __name__ == "__main__":
    main()
