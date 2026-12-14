"""Econometric Modeling, Machine Learning Yield Forecasting & SHAP Attribution.

Decomposes 40+ years of Nepal crop yields into long-term technological trends
and weather-induced anomalies using Newey–West OLS. Trains Ridge, Random Forest,
and XGBoost with time-series splits, and explains climate sensitivity via SHAP.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import statsmodels.api as sm
import xgboost as xgb

from src.config import (
    ECONOMETRIC_FIGURE_PATH,
    ECONOMETRIC_RESULTS_PATH,
    FIGURES_DIR,
    ML_COMPARISON_FIGURE_PATH,
    ML_METRICS_PATH,
    NATIONAL_SEASON_PATH,
    PROCESSED_DIR,
    SHAP_ATTRIBUTIONS_PATH,
    SHAP_FIGURE_PATH,
    YIELD_DETRENDING_PATH,
    YIELD_PREDICTIONS_PATH,
)
from src.data_loader import read_parquet, write_parquet

CLIMATE_FEATURES = ["rain_mm_z", "tmean_c_z", "dry_days_z", "heat_days_z"]
FEATURE_LABELS = {
    "rain_mm_z": "Rainfall Anomaly (rain_z)",
    "tmean_c_z": "Mean Temperature Anomaly (tmean_z)",
    "dry_days_z": "Dry-Day Duration (dry_days_z)",
    "heat_days_z": "Extreme Heat Stress (heat_days_z)",
}


def fit_econometric_models(
    national_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Fit OLS with Newey–West (HAC) standard errors (2 lags) to isolate tech trend vs climate.

    Model: Yield_t = beta_0 + beta_trend * year_c + sum(beta_k * Z_k,t) + eps_t
    """
    if national_df is None:
        national_df = read_parquet(NATIONAL_SEASON_PATH)

    models: dict[str, Any] = {}
    coef_rows: list[dict[str, Any]] = []
    detrended_rows: list[dict[str, Any]] = []

    for crop in ["maize", "wheat"]:
        sub = national_df[national_df["crop"] == crop].copy().sort_values("year").reset_index(drop=True)
        sub["year_c"] = sub["year"] - sub["year"].mean()

        features = ["year_c"] + CLIMATE_FEATURES
        X = sm.add_constant(sub[features])
        y = sub["yield_kg_ha"]

        # OLS with Newey-West standard errors (2 lags to account for autocorrelation)
        model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
        models[crop] = model

        # Decompose trend vs climate
        b0 = model.params["const"]
        b_trend = model.params["year_c"]
        tech_trend = b0 + b_trend * sub["year_c"]
        yield_anomaly = sub["yield_kg_ha"] - tech_trend
        fitted_total = model.fittedvalues
        climate_anomaly_pred = fitted_total - tech_trend

        for i, row in sub.iterrows():
            detrended_rows.append(
                {
                    "crop": crop,
                    "year": int(row["year"]),
                    "actual_yield": float(row["yield_kg_ha"]),
                    "tech_trend": float(tech_trend.iloc[i]),
                    "yield_anomaly": float(yield_anomaly.iloc[i]),
                    "climate_pred_anomaly": float(climate_anomaly_pred.iloc[i]),
                    "total_fitted_yield": float(fitted_total.iloc[i]),
                    "residual": float(model.resid.iloc[i]),
                    "rain_mm_z": float(row["rain_mm_z"]),
                    "tmean_c_z": float(row["tmean_c_z"]),
                    "dry_days_z": float(row["dry_days_z"]),
                    "heat_days_z": float(row["heat_days_z"]),
                }
            )

        conf_int = model.conf_int()
        for var in model.params.index:
            coef_rows.append(
                {
                    "crop": crop,
                    "variable": var,
                    "coef": float(model.params[var]),
                    "std_err": float(model.bse[var]),
                    "t_stat": float(model.tvalues[var]),
                    "p_value": float(model.pvalues[var]),
                    "ci_lower": float(conf_int.loc[var, 0]),
                    "ci_upper": float(conf_int.loc[var, 1]),
                    "r_squared": float(model.rsquared),
                    "adj_r_squared": float(model.rsquared_adj),
                    "n_obs": int(model.nobs),
                }
            )

    coef_df = pd.DataFrame(coef_rows)
    detrended_df = pd.DataFrame(detrended_rows)
    return models, coef_df, detrended_df


def evaluate_ml_forecasting(
    national_df: pd.DataFrame | None = None,
    holdout_start_year: int = 2018,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Train Ridge, Random Forest, and XGBoost using time-series split and out-of-sample holdout.

    The linear technology trend is fitted strictly on the training set (<= 2017) to prevent
    future leakage. ML models then learn non-linear climate anomaly mapping.
    """
    if national_df is None:
        national_df = read_parquet(NATIONAL_SEASON_PATH)

    metrics_rows: list[dict[str, Any]] = []
    preds_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, dict[str, Any]] = {}

    for crop in ["maize", "wheat"]:
        sub = national_df[national_df["crop"] == crop].copy().sort_values("year").reset_index(drop=True)

        train_mask = sub["year"] < holdout_start_year
        test_mask = sub["year"] >= holdout_start_year

        train = sub[train_mask].copy()
        test = sub[test_mask].copy()

        # Step 1: Fit technology trend on training period only
        trend_model = LinearRegression().fit(train[["year"]], train["yield_kg_ha"])
        train_trend = trend_model.predict(train[["year"]])
        test_trend = trend_model.predict(test[["year"]])

        train_anom = train["yield_kg_ha"] - train_trend
        test_anom = test["yield_kg_ha"] - test_trend

        X_train = train[CLIMATE_FEATURES].values
        y_train_anom = train_anom.values
        X_test = test[CLIMATE_FEATURES].values
        y_test_anom = test_anom.values

        # 5-fold TimeSeriesSplit cross-validation on training partition
        tscv = TimeSeriesSplit(n_splits=5)

        candidate_models: dict[str, Any] = {
            "OLS_Trend_Only": None,
            "Ridge": Ridge(alpha=1.0),
            "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42),
            "XGBoost": xgb.XGBRegressor(
                n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42, n_jobs=1
            ),
        }

        fitted_models[crop] = {"trend_model": trend_model}

        for name, model in candidate_models.items():
            # 1. Cross-validation evaluation
            cv_rmses, cv_maes, cv_r2s = [], [], []
            if model is not None:
                for fold_train_idx, fold_val_idx in tscv.split(X_train):
                    X_f_tr, y_f_tr = X_train[fold_train_idx], y_train_anom[fold_train_idx]
                    X_f_val, y_f_val = X_train[fold_val_idx], y_train_anom[fold_val_idx]

                    fold_model = (
                        Ridge(alpha=1.0)
                        if name == "Ridge"
                        else RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
                        if name == "RandomForest"
                        else xgb.XGBRegressor(
                            n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42, n_jobs=1
                        )
                    )
                    fold_model.fit(X_f_tr, y_f_tr)
                    f_pred = fold_model.predict(X_f_val)
                    cv_rmses.append(root_mean_squared_error(y_f_val, f_pred))
                    cv_maes.append(mean_absolute_error(y_f_val, f_pred))
                    cv_r2s.append(r2_score(y_f_val, f_pred))

                cv_rmse_mean = float(np.mean(cv_rmses))
                cv_mae_mean = float(np.mean(cv_maes))
                cv_r2_mean = float(np.mean(cv_r2s))

                # Fit on full training set
                model.fit(X_train, y_train_anom)
                fitted_models[crop][name] = model

                pred_train_anom = model.predict(X_train)
                pred_test_anom = model.predict(X_test)
            else:
                cv_rmse_mean = float(np.std(y_train_anom))
                cv_mae_mean = float(np.mean(np.abs(y_train_anom)))
                cv_r2_mean = 0.0
                pred_train_anom = np.zeros(len(train))
                pred_test_anom = np.zeros(len(test))

            # Full yield predictions (Trend + Anomaly)
            pred_train_yield = train_trend + pred_train_anom
            pred_test_yield = test_trend + pred_test_anom

            # Holdout performance metrics
            test_rmse = float(root_mean_squared_error(test["yield_kg_ha"], pred_test_yield))
            test_mae = float(mean_absolute_error(test["yield_kg_ha"], pred_test_yield))
            test_r2 = float(r2_score(test["yield_kg_ha"], pred_test_yield))
            test_mape = float(np.mean(np.abs((test["yield_kg_ha"] - pred_test_yield) / test["yield_kg_ha"])) * 100)

            train_rmse = float(root_mean_squared_error(train["yield_kg_ha"], pred_train_yield))
            train_r2 = float(r2_score(train["yield_kg_ha"], pred_train_yield))

            metrics_rows.append(
                {
                    "crop": crop,
                    "model": name,
                    "train_rmse": train_rmse,
                    "train_r2": train_r2,
                    "cv_rmse": cv_rmse_mean,
                    "cv_mae": cv_mae_mean,
                    "cv_r2": cv_r2_mean,
                    "holdout_rmse": test_rmse,
                    "holdout_mae": test_mae,
                    "holdout_r2": test_r2,
                    "holdout_mape": test_mape,
                }
            )

            # Record predictions for all harvest years
            for yr, act, prd in zip(train["year"], train["yield_kg_ha"], pred_train_yield):
                preds_rows.append(
                    {
                        "crop": crop,
                        "model": name,
                        "year": int(yr),
                        "split": "train",
                        "actual_yield": float(act),
                        "predicted_yield": float(prd),
                        "residual": float(act - prd),
                    }
                )
            for yr, act, prd in zip(test["year"], test["yield_kg_ha"], pred_test_yield):
                preds_rows.append(
                    {
                        "crop": crop,
                        "model": name,
                        "year": int(yr),
                        "split": "test_holdout",
                        "actual_yield": float(act),
                        "predicted_yield": float(prd),
                        "residual": float(act - prd),
                    }
                )

    metrics_df = pd.DataFrame(metrics_rows)
    preds_df = pd.DataFrame(preds_rows)
    return metrics_df, preds_df, fitted_models


def compute_shap_attributions(
    fitted_models: dict[str, dict[str, Any]],
    national_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compute TreeExplainer SHAP values to explain climate anomaly impact on yield."""
    if national_df is None:
        national_df = read_parquet(NATIONAL_SEASON_PATH)

    shap_rows: list[dict[str, Any]] = []
    shap_arrays: dict[str, np.ndarray] = {}

    for crop in ["maize", "wheat"]:
        sub = national_df[national_df["crop"] == crop].sort_values("year").reset_index(drop=True)
        X = sub[CLIMATE_FEATURES].values

        for m_name in ["RandomForest", "XGBoost"]:
            model = fitted_models[crop].get(m_name)
            if model is None:
                continue

            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X)
            # Handle potential multi-dimensional array from different SHAP versions
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[0]
            elif shap_vals.ndim == 3:
                shap_vals = shap_vals[:, :, 0]

            key = f"{crop}_{m_name}"
            shap_arrays[key] = shap_vals

            mean_abs = np.abs(shap_vals).mean(axis=0)
            ranked_idx = np.argsort(-mean_abs)

            for rank, idx in enumerate(ranked_idx, 1):
                feat = CLIMATE_FEATURES[idx]
                shap_rows.append(
                    {
                        "crop": crop,
                        "model": m_name,
                        "feature": feat,
                        "feature_label": FEATURE_LABELS[feat],
                        "mean_abs_shap": float(mean_abs[idx]),
                        "mean_signed_shap": float(shap_vals[:, idx].mean()),
                        "rank": int(rank),
                    }
                )

    shap_df = pd.DataFrame(shap_rows)
    return shap_df, shap_arrays


def plot_econometric_detrending(
    detrended_df: pd.DataFrame,
    save_path: Path = ECONOMETRIC_FIGURE_PATH,
) -> Path:
    """Plot dual-panel time-series decomposition: Observed Yield vs Tech Trend vs Fitted."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    for ax, crop, color in zip(axes, ["maize", "wheat"], ["#e67e22", "#2980b9"]):
        part = detrended_df[detrended_df["crop"] == crop].sort_values("year")

        ax.scatter(part["year"], part["actual_yield"], color="black", s=28, label="Observed Yield (FAOSTAT)", zorder=4)
        ax.plot(part["year"], part["tech_trend"], color="#7f8c8d", linestyle="--", linewidth=1.8, label="Technology Trend Line")
        ax.plot(part["year"], part["total_fitted_yield"], color=color, linewidth=2.2, label="Econometric OLS Fit (Trend + Weather)")

        # Highlight key drought years
        drought_years = part[part["dry_days_z"] > 1.5]
        for _, row in drought_years.iterrows():
            ax.axvline(row["year"], color="#e74c3c", alpha=0.2, linestyle=":")

        ax.set_title(f"{crop.capitalize()} Yield Detrending & Climate Sensitivity (1981–2023)", fontsize=11, fontweight="bold")
        ax.set_ylabel("Yield (kg/ha)", fontsize=10)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)

    axes[-1].set_xlabel("Harvest Year", fontsize=10)
    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_ml_comparison(
    metrics_df: pd.DataFrame,
    save_path: Path = ML_COMPARISON_FIGURE_PATH,
) -> Path:
    """Plot grouped bar charts comparing Out-of-Sample Holdout RMSE across models."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    crops = ["maize", "wheat"]
    models = ["OLS_Trend_Only", "Ridge", "RandomForest", "XGBoost"]
    palette = ["#95a5a6", "#3498db", "#2ecc71", "#e74c3c"]

    for ax, crop in zip([ax1, ax2], crops):
        sub = metrics_df[metrics_df["crop"] == crop].set_index("model").reindex(models)
        bars = ax.bar(sub.index, sub["holdout_rmse"], color=palette, width=0.55, edgecolor="black", linewidth=0.7)
        ax.set_title(f"{crop.capitalize()}: Holdout RMSE (2018–2023)", fontsize=11, fontweight="bold")
        ax.set_ylabel("RMSE (kg/ha)", fontsize=10)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(["Trend Only", "Ridge", "Random Forest", "XGBoost"], rotation=15, ha="right")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)

        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def plot_shap_attributions(
    shap_df: pd.DataFrame,
    save_path: Path = SHAP_FIGURE_PATH,
) -> Path:
    """Plot SHAP feature attribution rankings comparing Maize vs Wheat."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)

    # Use Random Forest as primary explainer
    rf_shap = shap_df[shap_df["model"] == "RandomForest"]

    for ax, crop, color in zip([ax1, ax2], ["maize", "wheat"], ["#e67e22", "#2980b9"]):
        part = rf_shap[rf_shap["crop"] == crop].sort_values("mean_abs_shap", ascending=True)
        ax.barh(part["feature_label"], part["mean_abs_shap"], color=color, edgecolor="black", linewidth=0.7)
        ax.set_title(f"{crop.capitalize()} SHAP Climate Attribution", fontsize=11, fontweight="bold")
        ax.set_xlabel("Mean Absolute SHAP Value (kg/ha)", fontsize=10)
        ax.grid(True, axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def run_modeling_pipeline() -> dict[str, Any]:
    """Execute complete Econometric & ML forecasting pipeline."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Econometric Modeling
    models, coef_df, detrended_df = fit_econometric_models()

    # 2. Machine Learning Forecasting
    metrics_df, preds_df, fitted_models = evaluate_ml_forecasting()

    # 3. SHAP Explainability
    shap_df, _ = compute_shap_attributions(fitted_models)

    # 4. Save CSV & Parquet outputs (CSV first, then convert to ZSTD Parquet)
    write_parquet(coef_df, ECONOMETRIC_RESULTS_PATH)
    write_parquet(detrended_df, YIELD_DETRENDING_PATH)
    write_parquet(metrics_df, ML_METRICS_PATH)
    write_parquet(preds_df, YIELD_PREDICTIONS_PATH)
    write_parquet(shap_df, SHAP_ATTRIBUTIONS_PATH)

    # 5. Generate Figures
    p_econ = plot_econometric_detrending(detrended_df)
    p_ml = plot_ml_comparison(metrics_df)
    p_shap = plot_shap_attributions(shap_df)

    summary = {
        "econometric": {
            crop: {
                "r_squared": float(models[crop].rsquared),
                "adj_r_squared": float(models[crop].rsquared_adj),
                "f_pvalue": float(models[crop].f_pvalue),
                "tech_trend_coef": float(models[crop].params["year_c"]),
                "tech_trend_pval": float(models[crop].pvalues["year_c"]),
            }
            for crop in ["maize", "wheat"]
        },
        "ml_holdout_rmse": {
            crop: metrics_df[metrics_df["crop"] == crop].set_index("model")["holdout_rmse"].to_dict()
            for crop in ["maize", "wheat"]
        },
        "top_shap_features": {
            crop: shap_df[(shap_df["crop"] == crop) & (shap_df["model"] == "RandomForest")]["feature"]
            .head(2)
            .tolist()
            for crop in ["maize", "wheat"]
        },
        "figures": [_rel_or_str(p_econ), _rel_or_str(p_ml), _rel_or_str(p_shap)],
    }
    return summary


def _rel_or_str(path: Path) -> str:
    from src.config import PROJECT_ROOT
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    print("Executing Econometric Modeling & ML Forecasting Pipeline...")
    res = run_modeling_pipeline()
    print("\n--- Econometric OLS Decomposition ---")
    for crop, stats in res["econometric"].items():
        print(
            f"{crop.capitalize():6}: R² = {stats['r_squared']:.3f} | Tech Trend = +{stats['tech_trend_coef']:.1f} kg/ha/yr (p={stats['tech_trend_pval']:.4f})"
        )

    print("\n--- ML Holdout Test RMSE (2018–2023) ---")
    for crop, rmses in res["ml_holdout_rmse"].items():
        print(f"{crop.capitalize():6}:", " | ".join(f"{m}: {v:.1f}" for m, v in rmses.items()))

    print("\n--- Top SHAP Attribution Features ---")
    for crop, feats in res["top_shap_features"].items():
        print(f"{crop.capitalize():6}: {', '.join(feats)}")

    print(f"\nGenerated Model Figures:\n- " + "\n- ".join(res["figures"]))


if __name__ == "__main__":
    main()
