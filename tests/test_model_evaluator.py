"""Tests for Econometric Modeling, ML Forecasting, and SHAP Attributions."""

import numpy as np
import pandas as pd

from src.config import (
    ECONOMETRIC_FIGURE_PATH,
    ECONOMETRIC_RESULTS_PATH,
    ML_COMPARISON_FIGURE_PATH,
    ML_METRICS_PATH,
    SHAP_ATTRIBUTIONS_PATH,
    SHAP_FIGURE_PATH,
    YIELD_DETRENDING_PATH,
    YIELD_PREDICTIONS_PATH,
    csv_path_for,
)
from src.model_evaluator import (
    compute_shap_attributions,
    evaluate_ml_forecasting,
    fit_econometric_models,
    run_modeling_pipeline,
)


def test_fit_econometric_models_and_decomposition():
    models, coef_df, detrended_df = fit_econometric_models()

    assert "maize" in models and "wheat" in models

    # Both models should explain > 90% of yield variance with tech trend + weather
    assert models["maize"].rsquared > 0.90
    assert models["wheat"].rsquared > 0.90

    # Maize rainfall coefficient should be positive and statistically significant (p < 0.05)
    maize_rain = coef_df[(coef_df["crop"] == "maize") & (coef_df["variable"] == "rain_mm_z")].iloc[0]
    assert maize_rain["coef"] > 0
    assert maize_rain["p_value"] < 0.05

    # Wheat dry days coefficient should be negative and statistically significant (p < 0.05)
    wheat_dry = coef_df[(coef_df["crop"] == "wheat") & (coef_df["variable"] == "dry_days_z")].iloc[0]
    assert wheat_dry["coef"] < 0
    assert wheat_dry["p_value"] < 0.05

    # Mathematical identity check: tech_trend + climate_pred_anomaly + residual == actual_yield
    reconstructed = (
        detrended_df["tech_trend"]
        + detrended_df["climate_pred_anomaly"]
        + detrended_df["residual"]
    )
    np.testing.assert_allclose(reconstructed, detrended_df["actual_yield"], rtol=1e-5)


def test_evaluate_ml_forecasting_holdout():
    metrics_df, preds_df, fitted_models = evaluate_ml_forecasting(holdout_start_year=2018)

    assert not metrics_df.empty
    assert not preds_df.empty
    assert "maize" in fitted_models and "wheat" in fitted_models

    expected_models = {"OLS_Trend_Only", "Ridge", "RandomForest", "XGBoost"}
    assert set(metrics_df["model"].unique()) == expected_models

    # Holdout years must be 2018-2023
    test_preds = preds_df[preds_df["split"] == "test_holdout"]
    assert set(test_preds["year"].unique()) == set(range(2018, 2024))

    # For Maize, Ridge and RF should improve holdout RMSE over Trend Only
    trend_rmse = metrics_df[(metrics_df["crop"] == "maize") & (metrics_df["model"] == "OLS_Trend_Only")]["holdout_rmse"].iloc[0]
    ridge_rmse = metrics_df[(metrics_df["crop"] == "maize") & (metrics_df["model"] == "Ridge")]["holdout_rmse"].iloc[0]
    assert ridge_rmse < trend_rmse


def test_compute_shap_attributions():
    _, _, fitted_models = evaluate_ml_forecasting()
    shap_df, shap_arrays = compute_shap_attributions(fitted_models)

    assert not shap_df.empty
    assert "maize_RandomForest" in shap_arrays
    assert "wheat_RandomForest" in shap_arrays

    # For Maize RF, rain_mm_z should be the top ranked driver
    maize_top = shap_df[(shap_df["crop"] == "maize") & (shap_df["model"] == "RandomForest") & (shap_df["rank"] == 1)].iloc[0]
    assert maize_top["feature"] == "rain_mm_z"


def test_run_modeling_pipeline_end_to_end():
    summary = run_modeling_pipeline()

    assert "econometric" in summary
    assert "ml_holdout_rmse" in summary
    assert "figures" in summary

    # CSV and Parquet outputs exist with matching row counts
    for path in (
        ECONOMETRIC_RESULTS_PATH,
        YIELD_DETRENDING_PATH,
        ML_METRICS_PATH,
        YIELD_PREDICTIONS_PATH,
        SHAP_ATTRIBUTIONS_PATH,
    ):
        csv_path = csv_path_for(path)
        assert csv_path.exists(), f"Missing CSV output: {csv_path}"
        assert path.exists(), f"Missing Parquet output: {path}"
        assert len(pd.read_csv(csv_path)) == len(pd.read_parquet(path))
        assert len(pd.read_parquet(path)) > 0

    # Figures exist
    assert ECONOMETRIC_FIGURE_PATH.exists()
    assert ML_COMPARISON_FIGURE_PATH.exists()
    assert SHAP_FIGURE_PATH.exists()

