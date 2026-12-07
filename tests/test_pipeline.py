"""Automated test suite verifying data integrity, statistics, leakage safety, and 12W forecasts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from walmart_analytics.config import (
    BACKTEST_METRICS_PATH,
    FORECAST_OUTPUT_PATH,
    INSIGHTS_JSON_PATH,
    RAW_CSV_PATH,
)
from walmart_analytics.data import (
    handle_missing_values,
    load_raw_walmart_data,
    prepare_clean_dataset,
)
from walmart_analytics.features import (
    build_future_exogenous_frame,
    compute_lag_features_per_store,
)
from walmart_analytics.stats_analysis import run_statistical_analysis


def test_raw_schema_and_chronology() -> None:
    df = load_raw_walmart_data(RAW_CSV_PATH)
    assert df.shape == (6435, 8)
    assert df["Store"].nunique() == 45
    assert df["Date"].min() == pd.Timestamp("2010-02-05")
    assert df["Date"].max() == pd.Timestamp("2012-10-26")
    # Every store must have exactly 143 contiguous weekly Fridays
    counts = df.groupby("Store")["Date"].count()
    assert (counts == 143).all()
    diffs = df.groupby("Store")["Date"].diff().dropna().dt.days.unique()
    assert list(diffs) == [7]


def test_missing_value_imputation_recovers_synthetic_nans() -> None:
    raw = load_raw_walmart_data(RAW_CSV_PATH)
    corrupted = raw.copy()
    corrupted.loc[5, "Weekly_Sales"] = np.nan
    corrupted.loc[150, "Temperature"] = np.nan
    corrupted.loc[300, "CPI"] = np.nan
    corrupted.loc[500, "Unemployment"] = np.nan
    corrupted.loc[700, "Holiday_Flag"] = np.nan

    cleaned, before, after = handle_missing_values(corrupted)
    assert before["Weekly_Sales"] == 1
    assert before["Temperature"] == 1
    assert all(v == 0 for v in after.values())
    assert cleaned["Weekly_Sales"].min() > 0


def test_statistical_answers_match_verified_findings() -> None:
    clean_df, report = prepare_clean_dataset(RAW_CSV_PATH, save_processed=False)
    assert report.duplicate_store_date_rows == 0
    insights = run_statistical_analysis(clean_df)
    s = insights.summary_json

    assert s["q1e_top_performing_stores"]["top_store"] == 20
    assert s["q1f_worst_store_and_significance"]["worst_store"] == 33
    assert s["q1f_worst_store_and_significance"]["welch_p_value"] < 1e-50
    assert s["q1b_seasonality"]["stl_seasonal_strength"] > 0.90
    assert s["q1b_seasonality"]["peak_month"] == "Dec"
    assert s["q1a_unemployment_impact"]["n_stores_sig_negative_fdr"] >= 10
    assert s["q1d_cpi_effect"]["n_stores_sig_positive_fdr"] >= 10
    assert s["q1d_cpi_effect"]["n_stores_sig_negative_fdr"] >= 5


def test_lag_features_have_zero_future_leakage() -> None:
    clean_df, _ = prepare_clean_dataset(RAW_CSV_PATH, save_processed=False)
    sub = clean_df[clean_df["Store"] == 1].copy()
    feat_orig = compute_lag_features_per_store(sub)

    # Perturb the final 12 rows dramatically and verify earlier rows are bit-for-bit identical
    perturbed = sub.copy()
    cutoff_idx = len(perturbed) - 12
    perturbed.iloc[cutoff_idx:, perturbed.columns.get_loc("Weekly_Sales")] *= 5.0
    feat_pert = compute_lag_features_per_store(perturbed)

    check_cols = ["log_lag_1", "log_lag_52", "log_roll_mean_12", "log_yoy_ratio_12w", "log_store_expanding_mean"]
    pd.testing.assert_frame_equal(
        feat_orig.iloc[:cutoff_idx][check_cols],
        feat_pert.iloc[:cutoff_idx][check_cols],
    )


def test_future_exogenous_horizon_alignment() -> None:
    clean_df, _ = prepare_clean_dataset(RAW_CSV_PATH, save_processed=False)
    fut = build_future_exogenous_frame(clean_df, horizon=12)
    assert len(fut) == 45 * 12
    # Thanksgiving 2012-11-23 and Christmas week 2012-12-28 must be flagged
    tg_flags = fut.loc[fut["Date"] == pd.Timestamp("2012-11-23"), "Holiday_Flag"].unique()
    xm_flags = fut.loc[fut["Date"] == pd.Timestamp("2012-12-28"), "Holiday_Flag"].unique()
    assert list(tg_flags) == [1]
    assert list(xm_flags) == [1]


def test_pipeline_outputs_and_forecast_invariants() -> None:
    assert FORECAST_OUTPUT_PATH.exists(), "Run run_pipeline.py before running output tests."
    assert BACKTEST_METRICS_PATH.exists()
    assert INSIGHTS_JSON_PATH.exists()

    fc = pd.read_csv(FORECAST_OUTPUT_PATH, parse_dates=["Date"])
    assert len(fc) == 45 * 12
    assert fc["Store"].nunique() == 45
    assert fc["Horizon_Week"].min() == 1 and fc["Horizon_Week"].max() == 12
    assert (fc["Predicted_Weekly_Sales"] > 0).all()
    assert (fc["PI_95_Lower"] <= fc["PI_80_Lower"]).all()
    assert (fc["PI_80_Lower"] <= fc["Predicted_Weekly_Sales"]).all()
    assert (fc["Predicted_Weekly_Sales"] <= fc["PI_80_Upper"]).all()
    assert (fc["PI_80_Upper"] <= fc["PI_95_Upper"]).all()

    bm = pd.read_csv(BACKTEST_METRICS_PATH)
    assert bm.iloc[0]["WAPE_Pct"] < 5.0
    assert bm.iloc[0]["R2"] > 0.97

    payload = json.loads(INSIGHTS_JSON_PATH.read_text(encoding="utf-8"))
    assert "statistical_insights" in payload and "data_quality" in payload


def test_streamlit_dashboard_renders_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app/streamlit_app.py", default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "Walmart" in at.title[0].value
