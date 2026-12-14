"""Interactive Web GIS Portal & Analytics Dashboard for Nepal Crop Climate Modeling.

Production-grade decision portal supporting spatial climate risk inspection,
econometric technological detrending, ML yield forecasting, and scenario simulation.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Configure page layout
st.set_page_config(
    page_title="Nepal Crop Climate Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Clean, professional typography & layout */
    .app-header {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 0.15rem;
    }
    .app-subtitle {
        font-size: 0.95rem;
        color: #64748b;
        margin-bottom: 1.15rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        border-bottom: 1px solid #e2e8f0;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 0.92rem;
        font-weight: 500;
        padding: 8px 16px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: 700 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Resolve paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_GIS_DIR = DATA_DIR / "raw" / "gis"

BOUNDARY_PATH = RAW_GIS_DIR / "nepal_districts.geojson"
DISTRICTS_PATH = PROCESSED_DIR / "districts.parquet"
DISTRICT_SEASON_PATH = PROCESSED_DIR / "district_season.parquet"
NATIONAL_SEASON_PATH = PROCESSED_DIR / "national_season.parquet"
AGROZONE_SEASON_PATH = PROCESSED_DIR / "agrozone_season.parquet"
CLIMATOLOGY_PATH = PROCESSED_DIR / "climatology_baseline.parquet"
CROP_YIELDS_PATH = PROCESSED_DIR / "crop_yields.parquet"
ECONOMETRIC_RESULTS_PATH = PROCESSED_DIR / "econometric_results.parquet"
YIELD_DETRENDING_PATH = PROCESSED_DIR / "yield_detrending.parquet"
ML_METRICS_PATH = PROCESSED_DIR / "ml_evaluation_metrics.parquet"
YIELD_PREDICTIONS_PATH = PROCESSED_DIR / "yield_predictions.parquet"
SHAP_ATTRIBUTIONS_PATH = PROCESSED_DIR / "shap_attributions.parquet"
AGROZONE_TRENDS_PATH = PROCESSED_DIR / "agrozone_climate_trends.parquet"
DISTRICT_VULNERABILITY_PATH = PROCESSED_DIR / "district_vulnerability.parquet"


@st.cache_data
def load_geojson():
    with open(BOUNDARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_data():
    dist_seasons = pd.read_parquet(DISTRICT_SEASON_PATH)
    national_seasons = pd.read_parquet(NATIONAL_SEASON_PATH)
    agro_seasons = pd.read_parquet(AGROZONE_SEASON_PATH)
    econ_coefs = pd.read_parquet(ECONOMETRIC_RESULTS_PATH)
    ml_metrics = pd.read_parquet(ML_METRICS_PATH)
    ml_preds = pd.read_parquet(YIELD_PREDICTIONS_PATH)
    shap_df = pd.read_parquet(SHAP_ATTRIBUTIONS_PATH)
    return (
        dist_seasons,
        national_seasons,
        agro_seasons,
        econ_coefs,
        ml_metrics,
        ml_preds,
        shap_df,
    )


# Load assets
geojson_data = load_geojson()
(
    dist_df,
    nat_df,
    agro_df,
    coef_df,
    metrics_df,
    preds_df,
    shap_df,
) = load_data()

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.title("Parameters")

selected_crop = st.sidebar.selectbox(
    "Crop",
    ["maize", "wheat"],
    format_func=lambda x: "Maize (Monsoon)" if x == "maize" else "Wheat (Winter)",
)

crop_years = sorted(dist_df[dist_df["crop"] == selected_crop]["year"].unique())
selected_year = st.sidebar.slider(
    "Harvest Year",
    min_value=int(min(crop_years)),
    max_value=int(max(crop_years)),
    value=1997 if selected_crop == "maize" else 2020,
    help="1997 was Nepal's historic monsoon drought; 2020 was a historically wet year.",
)

metric_options = {
    "rain_mm_z": "Monsoon Rainfall Anomaly (z-score)",
    "dry_days_z": "Drought Duration Anomaly (dry days z-score)",
    "heat_days": "Extreme Heat-Stress Days (Tmax ≥ Threshold)",
    "heavy_rain_days": "Heavy Rainfall Days (ETCCDI Extreme Days)",
    "tmean_c_z": "Mean Temperature Anomaly (z-score)",
}
selected_metric = st.sidebar.selectbox(
    "Climate Variable",
    list(metric_options.keys()),
    format_func=lambda x: metric_options[x],
)

st.sidebar.markdown("---")
st.sidebar.caption(
    """
    **Dataset Scope:**
    - 77 Districts (with Limpiyadhura & Lipulekh)
    - WMO 1991–2020 Climatological Baseline
    - 40+ Years Historical Series (1981–2023)
    - CSV + ZSTD Parquet Data Mart
    """
)

# ----------------- MAIN HEADER -----------------
st.markdown('<div class="app-header">Nepal Climate-Resilient Crop Yield Analytics</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Spatial Climatology (1981–2023) • Econometric Yield Detrending • ML Holdout Forecasting • SHAP Sensitivity</div>',
    unsafe_allow_html=True,
)

# ----------------- TAB STRUCTURE -----------------
tab_map, tab_models, tab_sim, tab_shap, tab_db = st.tabs(
    [
        "Spatial GIS Explorer",
        "Yield Detrending & Forecasting",
        "Climate Scenario Simulator",
        "Sensitivity Attribution (SHAP)",
        "Parquet & CSV Query Console",
    ]
)

# ================= TAB 1: SPATIAL GIS EXPLORER =================
with tab_map:
    year_data = dist_df[(dist_df["crop"] == selected_crop) & (dist_df["year"] == selected_year)].copy()

    # Top KPI row
    col1, col2, col3, col4 = st.columns(4)
    avg_metric = year_data[selected_metric].mean()
    max_dist = year_data.sort_values(selected_metric, ascending=False).iloc[0]
    min_dist = year_data.sort_values(selected_metric, ascending=True).iloc[0]
    terai_val = year_data[year_data["agro_zone"] == "Terai"][selected_metric].mean()

    col1.metric("National Mean Anomaly", f"{avg_metric:.2f}", help=metric_options[selected_metric])
    col2.metric(f"Highest: {max_dist['district']}", f"{max_dist[selected_metric]:.2f}")
    col3.metric(f"Lowest: {min_dist['district']}", f"{min_dist[selected_metric]:.2f}")
    col4.metric("Terai Breadbasket Mean", f"{terai_val:.2f}")

    # Side-by-side workstation layout
    col_map, col_inspector = st.columns([7, 5])

    with col_map:
        st.markdown(f"**District Choropleth: {selected_crop.capitalize()} ({selected_year})**")
        colorscale = "YlOrRd" if "dry" in selected_metric or "heat" in selected_metric else "Blues"
        fig_map = px.choropleth(
            year_data,
            geojson=geojson_data,
            featureidkey="properties.district_id",
            locations="district_id",
            color=selected_metric,
            hover_name="district",
            hover_data={
                "district_id": True,
                "province": True,
                "agro_zone": True,
                "elevation_m": ":.0f",
                selected_metric: ":.2f",
                "rain_mm": ":.1f",
                "dry_days": ":.0f",
            },
            color_continuous_scale=colorscale,
            range_color=(year_data[selected_metric].quantile(0.05), year_data[selected_metric].quantile(0.95)),
            labels={selected_metric: metric_options[selected_metric]},
        )
        fig_map.update_geos(fitbounds="locations", visible=False)
        fig_map.update_layout(
            margin={"r": 0, "t": 10, "l": 0, "b": 0},
            height=490,
            coloraxis_colorbar=dict(
                title=dict(text=metric_options[selected_metric], side="right"),
                thickness=12,
                len=0.75,
            ),
        )
        st.plotly_chart(fig_map, width="stretch")

    with col_inspector:
        st.markdown("**District Longitudinal Inspector**")
        dist_names = sorted(dist_df["district"].unique())
        selected_dist_name = st.selectbox(
            "Select District",
            dist_names,
            index=dist_names.index("Darchula") if "Darchula" in dist_names else 0,
            label_visibility="collapsed",
        )
        dist_history = dist_df[
            (dist_df["district"] == selected_dist_name) & (dist_df["crop"] == selected_crop)
        ].sort_values("year")
        meta = dist_history.iloc[0]

        dcol1, dcol2, dcol3 = st.columns(3)
        dcol1.caption(f"**Province:** {meta['province']}")
        dcol2.caption(f"**Zone:** {meta['agro_zone']}")
        dcol3.caption(f"**Elevation:** {meta['elevation_m']:.0f} m")

        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Scatter(
                x=dist_history["year"],
                y=dist_history["rain_mm_z"],
                name="Rainfall Anomaly (z)",
                line=dict(color="#2563eb", width=2),
            )
        )
        fig_dist.add_trace(
            go.Scatter(
                x=dist_history["year"],
                y=dist_history["dry_days_z"],
                name="Dry Days Anomaly (z)",
                line=dict(color="#d97706", width=2),
            )
        )
        fig_dist.add_hline(y=0, line_dash="dash", line_color="#94a3b8", opacity=0.8)
        fig_dist.update_layout(
            title=dict(text=f"{selected_dist_name}: 40-Year Anomaly Series (1981–2023)", font=dict(size=13)),
            xaxis_title="Year",
            yaxis_title="Anomaly (z-score)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
            height=370,
            margin=dict(l=35, r=15, t=35, b=30),
            template="plotly_white",
        )
        st.plotly_chart(fig_dist, width="stretch")

# ================= TAB 2: YIELD DETRENDING & FORECASTING =================
with tab_models:
    nat_crop = nat_df[nat_df["crop"] == selected_crop].sort_values("year")
    crop_preds = preds_df[preds_df["crop"] == selected_crop]

    fig_yield = go.Figure()
    # Observed FAOSTAT
    fig_yield.add_trace(
        go.Scatter(
            x=nat_crop["year"],
            y=nat_crop["yield_kg_ha"],
            mode="markers+lines",
            name="Observed Yield (FAOSTAT)",
            marker=dict(color="#0f172a", size=6),
            line=dict(color="#0f172a", width=1.2),
        )
    )

    # Random forest predictions
    rf_preds = crop_preds[crop_preds["model"] == "RandomForest"].sort_values("year")
    if not rf_preds.empty:
        fig_yield.add_trace(
            go.Scatter(
                x=rf_preds["year"],
                y=rf_preds["predicted_yield"],
                mode="lines",
                name="Random Forest Anomaly Model",
                line=dict(color="#16a34a", width=2.2),
            )
        )

    # Ridge predictions
    ridge_preds = crop_preds[crop_preds["model"] == "Ridge"].sort_values("year")
    if not ridge_preds.empty:
        fig_yield.add_trace(
            go.Scatter(
                x=ridge_preds["year"],
                y=ridge_preds["predicted_yield"],
                mode="lines",
                name="Ridge Regularized Anomaly Model",
                line=dict(color="#2563eb", width=1.8, dash="dot"),
            )
        )

    # Shaded Holdout window (2018–2023)
    fig_yield.add_vrect(
        x0=2017.5,
        x1=2023.5,
        fillcolor="rgba(245, 158, 11, 0.12)",
        layer="below",
        line_width=1,
        line_dash="dash",
        line_color="#d97706",
        annotation_text="Holdout Evaluation (2018–2023)",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#b45309"),
    )

    fig_yield.update_layout(
        title=dict(
            text=f"National {selected_crop.capitalize()} Yield: Observed vs. Climate Model Predictions",
            font=dict(size=14, color="#0f172a"),
        ),
        xaxis_title="Harvest Year",
        yaxis_title="Yield (kg/ha)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
        height=380,
        margin=dict(l=40, r=20, t=35, b=30),
        template="plotly_white",
    )
    st.plotly_chart(fig_yield, width="stretch")

    col_bench, col_reg = st.columns([1, 1])

    with col_bench:
        st.markdown("**Out-of-Sample Holdout Benchmark (2018–2023)**")
        crop_metrics = metrics_df[metrics_df["crop"] == selected_crop].copy()
        crop_metrics["holdout_rmse"] = crop_metrics["holdout_rmse"].round(1)
        crop_metrics["holdout_mae"] = crop_metrics["holdout_mae"].round(1)
        crop_metrics["holdout_mape"] = (crop_metrics["holdout_mape"].round(1).astype(str) + "%")
        crop_metrics["train_r2"] = crop_metrics["train_r2"].round(3)

        st.dataframe(
            crop_metrics[["model", "train_r2", "holdout_rmse", "holdout_mae", "holdout_mape"]].rename(
                columns={
                    "model": "Model",
                    "train_r2": "Train R²",
                    "holdout_rmse": "Holdout RMSE (kg/ha)",
                    "holdout_mae": "Holdout MAE (kg/ha)",
                    "holdout_mape": "Holdout MAPE",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with col_reg:
        st.markdown("**Econometric Specification (Newey–West HAC OLS)**")
        crop_coefs = coef_df[coef_df["crop"] == selected_crop].copy()
        st.dataframe(
            crop_coefs[
                ["variable", "coef", "std_err", "t_stat", "p_value", "ci_lower", "ci_upper"]
            ].round(3).rename(
                columns={
                    "variable": "Variable",
                    "coef": "β (kg/ha)",
                    "std_err": "HAC SE",
                    "t_stat": "t-stat",
                    "p_value": "p-value",
                    "ci_lower": "95% CI Lower",
                    "ci_upper": "95% CI Upper",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption("Standard errors corrected for autocorrelation and heteroskedasticity (Newey–West maxlags=2).")

# ================= TAB 3: SCENARIO SIMULATOR =================
with tab_sim:
    sim_col1, sim_col2 = st.columns([1, 1])

    with sim_col1:
        st.markdown(f"**Climate Shock Sliders ({selected_crop.capitalize()})**")
        delta_rain = st.slider("Monsoon Rainfall Anomaly (Δσ)", -2.5, 2.5, 0.0, 0.1)
        delta_dry = st.slider("Drought Duration Anomaly (Δσ)", -2.0, 3.0, 0.0, 0.1)
        delta_temp = st.slider("Mean Temperature Anomaly (Δσ)", -2.0, 3.0, 0.0, 0.1)
        delta_heat = st.slider("Extreme Heat Days Anomaly (Δσ)", 0.0, 3.0, 0.0, 0.1)

    with sim_col2:
        st.markdown("**Projected Harvest Impact**")
        crop_c = coef_df[coef_df["crop"] == selected_crop].set_index("variable")["coef"].to_dict()

        impact_kg_ha = (
            delta_rain * crop_c.get("rain_mm_z", 0.0)
            + delta_dry * crop_c.get("dry_days_z", 0.0)
            + delta_temp * crop_c.get("tmean_c_z", 0.0)
            + delta_heat * crop_c.get("heat_days_z", 0.0)
        )

        base_yield = nat_crop["yield_kg_ha"].iloc[-1]
        sim_yield = base_yield + impact_kg_ha
        pct_change = (impact_kg_ha / base_yield) * 100

        mcol1, mcol2 = st.columns(2)
        mcol1.metric("Simulated National Yield", f"{sim_yield:.1f} kg/ha", delta=f"{impact_kg_ha:+.1f} kg/ha")
        mcol2.metric("Relative Harvest Impact", f"{pct_change:+.2f}%", delta=f"{impact_kg_ha:+.1f} kg/ha")

        comp_df = pd.DataFrame(
            {
                "Shock Component": ["Rainfall", "Dry Days", "Temperature", "Heat Stress"],
                "Yield Impact (kg/ha)": [
                    delta_rain * crop_c.get("rain_mm_z", 0.0),
                    delta_dry * crop_c.get("dry_days_z", 0.0),
                    delta_temp * crop_c.get("tmean_c_z", 0.0),
                    delta_heat * crop_c.get("heat_days_z", 0.0),
                ],
            }
        )
        fig_comp = px.bar(
            comp_df,
            x="Shock Component",
            y="Yield Impact (kg/ha)",
            color="Yield Impact (kg/ha)",
            color_continuous_scale="RdYlGn",
            text_auto=".1f",
        )
        fig_comp.update_layout(height=240, margin=dict(l=20, r=20, t=15, b=15), template="plotly_white")
        st.plotly_chart(fig_comp, width="stretch")

# ================= TAB 4: SHAP EXPLAINABILITY =================
with tab_shap:
    shap_crop = shap_df[shap_df["crop"] == selected_crop].copy()
    fig_shap = px.bar(
        shap_crop,
        x="mean_abs_shap",
        y="feature_label",
        color="model",
        barmode="group",
        orientation="h",
        labels={"mean_abs_shap": "Mean |SHAP Value| (Impact on Yield, kg/ha)", "feature_label": "Feature"},
        title=f"Climate Feature Importance: {selected_crop.capitalize()} (Random Forest vs. XGBoost)",
        color_discrete_map={"RandomForest": "#16a34a", "XGBoost": "#2563eb"},
    )
    fig_shap.update_layout(height=380, template="plotly_white", margin=dict(l=40, r=20, t=35, b=20))
    st.plotly_chart(fig_shap, width="stretch")

    st.markdown("**Empirical Findings & Agronomic Takeaways**")
    if selected_crop == "maize":
        st.markdown(
            """
            - **Monsoon Moisture Dominance:** Seasonal rainfall anomaly (`rain_mm_z`) is the leading yield driver (+220.4 kg/ha per 1.0σ, mean SHAP ~48.5 kg/ha). Adequate rainfall during the June–September vegetative and silking window is essential for national yield stability.
            - **Lowland Heat Sensitivity:** Terai districts average **33.2 extreme heat days** per maize season (vs. 2.1 in the Hills and 0.0 in the Mountains); heat stress during flowering inhibits pollination. High-temperature resilience requires drought-tolerant cultivars and supplemental irrigation ponds.
            """
        )
    else:
        st.markdown(
            """
            - **Winter Temperature & Dryness Volatility:** Mean temperature (`tmean_c_z`, ~39.3 kg/ha in RF / ~46.0 kg/ha in XGBoost) along with extreme heat (`heat_days_z`, ~14.5 kg/ha in RF) and winter dry-day duration (`dry_days_z`, -88.1 kg/ha per SD in HAC OLS) govern winter wheat volatility.
            - **Terminal Heat Stress:** Warm anomalies in February–March during the grain-filling phase accelerate crop maturity and reduce grain weight. Early sowing and winter wheat irrigation mitigate yield penalties.
            """
        )

# ================= TAB 5: PARQUET & CSV QUERY CONSOLE =================
with tab_db:
    st.markdown("**DuckDB SQL Console over Processed Parquet & CSV Tables (`data/processed/`)**")

    with st.expander("Available Tables & Views", expanded=False):
        st.markdown(
            """
            | Name | Type | Source File | Description |
            | :--- | :--- | :--- | :--- |
            | `districts` | View | `districts.parquet` | 77 district metadata and coordinates |
            | `district_seasons` | View | `district_season.parquet` | Seasonal aggregates and 1991–2020 standardized z-scores |
            | `national_seasons` | View | `national_season.parquet` | National-level climate anomalies joined with FAOSTAT yields |
            | `agrozone_seasons` | View | `agrozone_season.parquet` | Agro-ecological zone seasonal aggregates |
            | `climatology_baseline` | View | `climatology_baseline.parquet` | 1991–2020 climatology mean and std normals |
            | `crop_yields` | View | `crop_yields.csv` | National FAOSTAT maize and wheat yields |
            | `econometric_coefficients` | View | `econometric_results.parquet` | Newey–West HAC OLS regression parameters and confidence intervals |
            | `yield_detrending` | View | `yield_detrending.parquet` | Trend vs. climate anomaly decomposition |
            | `ml_metrics` | View | `ml_evaluation_metrics.parquet` | Cross-validation and holdout metrics |
            | `ml_predictions` | View | `yield_predictions.parquet` | Out-of-sample holdout predictions, observed yields, and residuals |
            | `shap_attributions` | View | `shap_attributions.parquet` | Mean absolute SHAP values across models and features |
            | `agrozone_climate_trends` | View | `agrozone_climate_trends.parquet` | 43-year decadal climate trends across Terai, Hill, and Mountain zones |
            | `district_vulnerability` | View | `district_vulnerability.parquet` | 77-district multi-hazard Climate Vulnerability Index (CVI) rankings |
            | `v_severe_droughts` | View | Derived | Filtered seasons with severe dry anomalies (`dry_days_z >= 1.5`) |
            | `v_terai_heat_stress` | View | Derived | Terai lowland extreme heat stress seasons |
            """
        )

    preset_queries = {
        "Severe Drought Seasons (dry_days_z ≥ 1.5)": "SELECT year, crop, district, agro_zone, dry_days_z, rain_mm_z FROM v_severe_droughts LIMIT 15;",
        "Terai Extreme Heat Stress Seasons": "SELECT year, crop, district, heat_days, heat_days_z FROM v_terai_heat_stress LIMIT 15;",
        "Top 15 Climate-Vulnerable Districts (Maize)": "SELECT vulnerability_rank, district, agro_zone, round(vulnerability_index, 3) as cvi, round(mean_heat_days, 1) as mean_heat_days, drought_seasons FROM district_vulnerability WHERE crop = 'maize' ORDER BY vulnerability_rank LIMIT 15;",
        "Agro-Zone Decadal Climate Trends": "SELECT crop, agro_zone, variable, slope_per_decade, p_value FROM agrozone_climate_trends WHERE p_value < 0.05 ORDER BY crop, agro_zone, p_value;",
        "Econometric HAC Coefficients": "SELECT crop, variable, round(coef, 2) as coef, round(std_err, 2) as se, round(p_value, 4) as pval FROM econometric_coefficients;",
        "ML Holdout Predictions (2018–2023)": "SELECT crop, model, year, round(actual_yield, 1) as actual, round(predicted_yield, 1) as pred, round(residual, 1) as err FROM ml_predictions WHERE split = 'test_holdout' LIMIT 15;",
    }

    q_col1, q_col2 = st.columns([1, 2])
    with q_col1:
        selected_query_label = st.selectbox("Preset Queries", list(preset_queries.keys()))
    default_sql = preset_queries[selected_query_label]

    user_sql = st.text_area("SQL Query", value=default_sql, height=80)

    btn_col1, btn_col2 = st.columns([1, 4])
    with btn_col1:
        run_query = st.button("Execute SQL", type="primary")

    if run_query:
        conn = duckdb.connect()
        try:
            table_sources = {
                "districts": DISTRICTS_PATH,
                "district_seasons": DISTRICT_SEASON_PATH,
                "national_seasons": NATIONAL_SEASON_PATH,
                "agrozone_seasons": AGROZONE_SEASON_PATH,
                "climatology_baseline": CLIMATOLOGY_PATH,
                "econometric_coefficients": ECONOMETRIC_RESULTS_PATH,
                "yield_detrending": YIELD_DETRENDING_PATH,
                "ml_metrics": ML_METRICS_PATH,
                "ml_predictions": YIELD_PREDICTIONS_PATH,
                "shap_attributions": SHAP_ATTRIBUTIONS_PATH,
                "agrozone_climate_trends": AGROZONE_TRENDS_PATH,
                "district_vulnerability": DISTRICT_VULNERABILITY_PATH,
            }
            for view_name, path in table_sources.items():
                if path.exists():
                    escaped = str(path).replace("'", "''")
                    conn.execute(f"CREATE VIEW {view_name} AS SELECT * FROM read_parquet('{escaped}');")

            if CROP_YIELDS_PATH.exists():
                escaped_yields = str(CROP_YIELDS_PATH).replace("'", "''")
                conn.execute(f"CREATE VIEW crop_yields AS SELECT * FROM read_parquet('{escaped_yields}');")
            else:
                escaped_yields_csv = str(CROP_YIELDS_PATH.with_suffix(".csv")).replace("'", "''")
                conn.execute(f"CREATE VIEW crop_yields AS SELECT * FROM read_csv_auto('{escaped_yields_csv}', header=true);")

            conn.execute(
                """
                CREATE VIEW v_severe_droughts AS
                SELECT year, crop, district_id, district, province, agro_zone, dry_days, dry_days_z, rain_mm, rain_mm_z
                FROM district_seasons
                WHERE dry_days_z >= 1.5
                ORDER BY dry_days_z DESC;
                """
            )
            conn.execute(
                """
                CREATE VIEW v_terai_heat_stress AS
                SELECT year, crop, district_id, district, tmax_c, heat_days, heat_days_z
                FROM district_seasons
                WHERE agro_zone = 'Terai' AND heat_days > 0
                ORDER BY heat_days DESC;
                """
            )
            result_df = conn.execute(user_sql).fetchdf()
            st.dataframe(result_df, width="stretch")
            st.caption(f"Returned {len(result_df)} rows.")
            csv_data = result_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV", data=csv_data, file_name="query_results.csv", mime="text/csv")
        except Exception as e:
            st.error(f"SQL Error: {e}")
        finally:
            conn.close()
