# Nepal Climate-Resilient Crop Yield Analytics

Spatial climate features, 40 years of daily weather, and econometric and machine-learning yield models for maize and wheat across Nepal’s Terai, Hill, and Mountain districts.

![National maize and wheat climate anomalies, 1981–2023](data/figures/national_climate_anomalies.png)

## Overview

This project analyzes the intersection of climate variability and crop productivity across Nepal's 77 districts from 1981 to 2023. It couples daily agroclimatology with national crop yields to separate long-term technological trend growth from weather-induced anomalies using Newey–West HAC OLS, machine learning forecasting (Ridge, Random Forest, XGBoost), and TreeSHAP explainability.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run Unified Pipeline (CSV Export, Parquet Conversion, Econometrics, ML & Analysis)
python -m src.pipeline

# 2. Run Standalone Agro-Zone Trend & Vulnerability Analysis
python -m src.analysis

# 3. Launch Streamlit Web GIS Portal
streamlit run app/app.py

# 4. Run Test Suite
pytest -v
```


## Repository

```
nepal-climate-crop-analytics/
├── data/
│   ├── raw/
│   │   ├── climate/climate_daily.csv            # 1,209,285 daily NASA POWER records
│   │   ├── yields/faostat_nepal_maize_wheat_yield.csv  # 1981–2023 FAOSTAT yields
│   │   └── gis/district_coords.csv, nepal_districts.geojson
│   ├── processed/                               # Clean UTF-8 CSVs + ZSTD Parquet tables
│   │   ├── climate_daily.parquet
│   │   ├── districts.csv / .parquet
│   │   ├── district_season.csv / .parquet
│   │   ├── agrozone_season.csv / .parquet
│   │   ├── national_season.csv / .parquet
│   │   ├── climatology_baseline.csv / .parquet
│   │   ├── crop_yields.csv / .parquet
│   │   ├── econometric_results.csv / .parquet
│   │   ├── yield_detrending.csv / .parquet
│   │   ├── ml_evaluation_metrics.csv / .parquet
│   │   ├── yield_predictions.csv / .parquet
│   │   ├── shap_attributions.csv / .parquet
│   │   ├── agrozone_climate_trends.csv / .parquet
│   │   └── district_vulnerability.csv / .parquet
│   └── figures/
├── notebooks/
│   └── nepal_crop_climate_analysis.ipynb        # End-to-end analysis walkthrough
├── src/
│   ├── config.py                                # Paths, thresholds, and window definitions
│   ├── data_loader.py                           # Data ingestion, CSV export, and Parquet conversion
│   ├── feature_engineering.py                   # Window slicing, completeness, z-scores
│   ├── model_evaluator.py                       # Econometric OLS, ML models, and SHAP
│   ├── analysis.py                              # Agro-zone trends, district CVI, and climate/GIS plots
│   └── pipeline.py                              # End-to-end pipeline execution
├── app/
│   └── app.py                                   # Streamlit Web GIS application
├── tests/
│   ├── test_season_windows.py
│   ├── test_gis_and_data.py
│   ├── test_model_evaluator.py
│   ├── test_analysis.py
│   └── test_app.py
├── BLOG.md                                      # Narrative data-storytelling blog post
├── pytest.ini
├── requirements.txt
└── README.md
```

## Data

- **Climate:** `data/raw/climate/climate_daily.csv` contains NASA POWER agroclimatology for 77 district centroids from 1981-01-01 through 2023-12-31 (1,209,285 rows; no missing values in `tmax_c`, `tmin_c`, or `precip_mm`).
- **Yields:** `data/raw/yields/faostat_nepal_maize_wheat_yield.csv` contains national maize and wheat yield series in kg/ha (1981–2023).
- **Boundaries:** `data/raw/gis/nepal_districts.geojson` defines 77 district features matching Nepal's official revised political map (2020) including **Limpiyadhura, Lipulekh, and Kalapani** in Darchula district (extending to 30.473°N).
- **Processed Storage (CSV → Parquet):** Every processed table is saved as a clean UTF-8 CSV in `data/processed/*.csv` and converted into a typed ZSTD-compressed `.parquet` file (`data/processed/*.parquet`).
- **Agro-ecological zones:** 21 Terai, 43 Hill, and 13 Mountain districts.

## Crop Windows and Completeness

Seasons are defined by harvest-year agronomic windows:

| Crop | Window | Length | Completeness Rule |
| :--- | :--- | :--- | :--- |
| **Maize** | 1 June – 30 September | 122 days | Kept if `n_days == 122` |
| **Wheat** | 1 November (t-1) – 31 March (t) | 151 / 152 days | Kept if `n_days == 151` (or 152 in leap years) |

Wheat 1981 is excluded because daily records begin on 1981-01-01 (incomplete 90-day window). Maize 1981–2023 has 3,311 complete district-seasons; wheat 1982–2023 has 3,234 complete district-seasons.

**Extreme Weather Thresholds:**
- Dry day: `precip_mm < 1`
- Heavy rain: Maize `precip_mm >= 50` (ETCCDI R50mm); Wheat `precip_mm >= 20` (R20mm)
- Heat day: Maize `tmax_c >= 35` °C; Wheat `tmax_c >= 30` °C

## Z-Scores (WMO 1991–2020)

Anomalies are standardized against the fixed WMO 1991–2020 baseline:

$$z_{i,t} = \frac{x_{i,t} - \bar{x}_{i,1991–2020}}{s_{i,1991–2020}}$$

On the 1991–2020 national sample, each z-score series has mean 0 and standard deviation 1.

## Climate Findings

- **Heat stress is concentrated in the Terai:** During the maize season, Terai districts average 33.2 heat days ($T_{\max} \ge 35^\circ\text{C}$), compared to 2.1 in the Hills and 0.0 in the Mountains.
- **Monsoon rainfall gradient:** Baseline maize rainfall averages 899 mm in the Terai, 782 mm in the Hills, and 539 mm in the Mountains. Dry days follow the reverse pattern: 34 / 37 / 45.
- **1997 national drought:** National maize dry-day z = +1.90, rainfall z = −1.34 across all three ecological belts.
- **Dry winter seasons:** Baseline wheat rainfall is only 57–69 mm, with ~141 dry days out of 151/152.
- **Recent seasons:** The 2018–2023 holdout period was predominantly wet (e.g., maize 2021 rainfall z = +2.08, wheat 2020 rainfall z = +3.39).

![Maize-season heat days by agro-ecological zone](data/figures/agrozone_heat_days.png)

## Econometric Modeling & ML Forecasting

### Econometric Specification (Newey–West HAC OLS)

$$\text{yield}_t = \beta_0 + \beta_{\text{trend}} \cdot \text{year\_c}_t + \beta_{\text{rain}} \cdot \text{rain\_z}_t + \beta_{\text{temp}} \cdot \text{tmean\_z}_t + \beta_{\text{dry}} \cdot \text{dry\_days\_z}_t + \beta_{\text{heat}} \cdot \text{heat\_days\_z}_t + \varepsilon_t$$

- **Maize Model ($R^2 = 0.935$):** Technology trend is $+29.5\text{ kg/ha/yr}$ ($p < 0.001$). Monsoon rainfall anomaly is positive and significant ($+220.4\text{ kg/ha}$ per standard deviation, $p = 0.002$).
- **Wheat Model ($R^2 = 0.955$):** Technology trend is $+44.7\text{ kg/ha/yr}$ ($p < 0.001$). Winter dry days are negative and significant ($-88.1\text{ kg/ha}$ per standard deviation, $p = 0.018$).

![Econometric Detrending & Climate Sensitivity](data/figures/econometric_detrending_maize_wheat.png)

### Out-of-Sample Machine Learning (2018–2023 Holdout)

Models are trained on harvest years $\le 2017$ with 5-fold `TimeSeriesSplit` cross-validation:

- **Maize:** Holdout RMSE drops from $453.0\text{ kg/ha}$ (Trend Only) to **$379.8\text{ kg/ha}$** with Ridge and **$393.6\text{ kg/ha}$** with Random Forest.
- **Wheat:** Holdout RMSE drops from $326.4\text{ kg/ha}$ (Trend Only) to **$268.1\text{ kg/ha}$** with Ridge and **$290.0\text{ kg/ha}$** with Random Forest.

![ML Model Comparison](data/figures/ml_model_comparison.png)

### SHAP Feature Importance

TreeSHAP attribution ranks the relative impact of each climate anomaly feature on yield predictions:

- **Maize:** Rainfall anomaly (`rain_mm_z`) is the leading driver ($48.5\text{ kg/ha}$ mean |SHAP| in Random Forest), followed by mean temperature (`tmean_c_z`, $10.7\text{ kg/ha}$).
- **Wheat:** Mean temperature (`tmean_c_z`, $39.3\text{ kg/ha}$ in Random Forest) and extreme heat (`heat_days_z`, $14.5\text{ kg/ha}$) / dry-day duration (`dry_days_z`, $11.2\text{ kg/ha}$ in XGBoost) drive winter yield volatility.

![SHAP Feature Importance](data/figures/shap_feature_importance.png)

## Interactive Web GIS Portal

Launch the Streamlit app:
```bash
streamlit run app/app.py
```

The portal includes five modules:
1. **Spatial GIS Explorer:** 77-district choropleth map and 40-year historical district anomaly series.
2. **Yield Detrending & Forecasting:** National observed vs. predicted yield trajectories with out-of-sample holdout shading.
3. **Climate Scenario Simulator:** Interactive slider-based climate anomaly stress-testing with yield impact breakdown.
4. **Sensitivity Attribution (SHAP):** TreeSHAP feature attribution bars and crop-specific agronomic notes.
5. **Parquet & CSV Query Console:** DuckDB SQL editor with preset queries and CSV download over the processed Parquet and CSV tables.

## Tests

Run the test suite:
```bash
pytest -v
```

Tests verify:
- `tests/test_season_windows.py`: Window lengths, leap year handling, and WMO baseline calculations.
- `tests/test_gis_and_data.py`: 77-district GeoJSON topology (including Limpiyadhura/Lipulekh) and CSV/Parquet consistency.
- `tests/test_model_evaluator.py`: Econometric decomposition, HAC standard errors, ML holdout metrics, and SHAP rankings.
- `tests/test_analysis.py`: Agro-zone decadal trends, 77-district vulnerability rankings, and generated figures.
- `tests/test_app.py`: Streamlit asset existence and scenario simulation logic.
