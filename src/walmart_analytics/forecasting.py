"""Multi-model 12-week retail sales forecasting, rolling-origin CV, and conformal intervals."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor

from walmart_analytics.config import FORECAST_HORIZON_WEEKS, MODELS_DIR, RANDOM_STATE
from walmart_analytics.features import (
    FEATURE_COLUMNS_MODEL,
    add_calendar_and_holiday_indicators,
    build_future_exogenous_frame,
    compute_lag_features_per_store,
)


@dataclass
class ForecastBundle:
    """Results from backtesting, model comparison, and final 12-week store forecasts."""

    benchmark_metrics: pd.DataFrame
    fold_metrics: pd.DataFrame
    store_accuracy: pd.DataFrame
    future_forecasts: pd.DataFrame
    oof_predictions: pd.DataFrame
    best_model_name: str
    ensemble_weights: dict[str, float]
    residual_quantiles_by_horizon: dict[int, dict[str, float]]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute retail forecasting accuracy metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    abs_err = np.abs(err)

    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(abs_err))
    wape = float(np.sum(abs_err) / np.sum(np.abs(y_true)) * 100.0) if np.sum(np.abs(y_true)) > 0 else 0.0
    mape = float(np.mean(abs_err / np.maximum(np.abs(y_true), 1.0)) * 100.0)
    smape = float(
        np.mean(2.0 * abs_err / np.maximum(np.abs(y_true) + np.abs(y_pred), 1.0)) * 100.0
    )
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    bias_pct = float(np.sum(err) / np.sum(y_true) * 100.0) if np.sum(y_true) > 0 else 0.0
    return {
        "RMSE": rmse,
        "MAE": mae,
        "WAPE_Pct": wape,
        "MAPE_Pct": mape,
        "SMAPE_Pct": smape,
        "R2": r2,
        "Bias_Pct": bias_pct,
    }


def _predict_seasonal_naive(train_df: pd.DataFrame, future_df: pd.DataFrame) -> np.ndarray:
    """Baseline: exact 52-week seasonal naive forecast y_{t-52}."""
    lookup = train_df.set_index(["Store", "Date"])["Weekly_Sales"].to_dict()
    store_means = train_df.groupby("Store")["Weekly_Sales"].mean().to_dict()
    preds = []
    for row in future_df.itertuples(index=False):
        lag_dt = row.Date - pd.Timedelta(weeks=52)
        val = lookup.get((row.Store, lag_dt), store_means[row.Store])
        preds.append(float(val))
    return np.asarray(preds, dtype=float)


def _predict_drift_adjusted_seasonal(train_df: pd.DataFrame, future_df: pd.DataFrame) -> np.ndarray:
    """Statistical baseline: 52-week seasonal lag scaled by store trailing 12w YoY growth ratio."""
    lookup = train_df.set_index(["Store", "Date"])["Weekly_Sales"].to_dict()
    yoy_ratio_map: dict[int, float] = {}
    store_means: dict[int, float] = {}
    for store_id, grp in train_df.groupby("Store"):
        s = grp.sort_values("Date")["Weekly_Sales"].to_numpy()
        store_means[int(store_id)] = float(np.mean(s))
        if len(s) >= 64:
            recent = float(np.mean(s[-12:]))
            prior_yr = float(np.mean(s[-64:-52]))
            ratio = np.clip(recent / prior_yr, 0.70, 1.35) if prior_yr > 0 else 1.0
        else:
            ratio = 1.0
        yoy_ratio_map[int(store_id)] = float(ratio)

    preds = []
    for row in future_df.itertuples(index=False):
        lag_dt = row.Date - pd.Timedelta(weeks=52)
        base = lookup.get((row.Store, lag_dt), store_means[row.Store])
        preds.append(float(base * yoy_ratio_map[row.Store]))
    return np.asarray(preds, dtype=float)


def _predict_holt_winters_per_store(train_df: pd.DataFrame, future_df: pd.DataFrame) -> np.ndarray:
    """Fit per-store Holt-Winters Exponential Smoothing (52w seasonality) with graceful fallback."""
    store_preds: dict[tuple[int, pd.Timestamp], float] = {}
    drift_fallback = _predict_drift_adjusted_seasonal(train_df, future_df)
    fallback_map = {
        (int(r.Store), r.Date): float(p)
        for r, p in zip(future_df.itertuples(index=False), drift_fallback)
    }

    for store_id, grp in train_df.groupby("Store"):
        g = grp.sort_values("Date").reset_index(drop=True)
        fut_dates = sorted(future_df.loc[future_df["Store"] == store_id, "Date"].tolist())
        horizon = len(fut_dates)
        y = g["Weekly_Sales"].to_numpy(dtype=float)

        if len(y) >= 104:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = ExponentialSmoothing(
                        y,
                        trend="add",
                        damped_trend=True,
                        seasonal="mul",
                        seasonal_periods=52,
                        initialization_method="estimated",
                    ).fit(optimized=True, use_brute=False)
                    fc = np.clip(fit.forecast(horizon), 1000.0, None)
                    for dt, val in zip(fut_dates, fc):
                        store_preds[(int(store_id), dt)] = float(val)
                    continue
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                pass  # Fallback to drift-adjusted seasonal naive below when ETS fails to converge

        # Fallback when < 2 full 52-week cycles (e.g., Fold 1 has 91 weeks) or convergence issue
        for dt in fut_dates:
            store_preds[(int(store_id), dt)] = fallback_map[(int(store_id), dt)]

    return np.asarray(
        [store_preds[(int(r.Store), r.Date)] for r in future_df.itertuples(index=False)],
        dtype=float,
    )


def _fit_and_predict_global_ml(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    estimator_factory: Any,
    target_mode: str = "yoy_residual",
) -> tuple[np.ndarray, Any]:
    """Train a global panel regressor and roll forward H weeks step-by-step per store.

    target_mode:
    - 'yoy_residual': predicts log(Weekly_Sales / lag_52), preserving multiplicative holiday surges
      while capturing store-specific macro & trend adjustments without tree extrapolation limits.
    - 'log_level': predicts log1p(Weekly_Sales) directly.
    """
    feat_train = compute_lag_features_per_store(train_df)
    valid_mask = feat_train["log_lag_52"].notna() & feat_train["Weekly_Sales"].notna()
    fit_df = feat_train.loc[valid_mask].copy()

    X_train = fit_df[FEATURE_COLUMNS_MODEL]
    if target_mode == "yoy_residual":
        y_train = np.log1p(fit_df["Weekly_Sales"].to_numpy()) - fit_df["log_lag_52"].to_numpy()
    elif target_mode == "log_level":
        y_train = np.log1p(fit_df["Weekly_Sales"].to_numpy())
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    model = estimator_factory()
    model.fit(X_train, y_train)

    # Recursive multi-step inference across all 45 stores simultaneously (1 step per horizon week)
    hist_tail = (
        train_df.sort_values(["Store", "Date"])
        .groupby("Store", group_keys=False)
        .tail(70)
        .copy()
    )
    future_sorted = future_df.sort_values(["Date", "Store"]).reset_index(drop=True)
    future_dates = sorted(future_sorted["Date"].unique())

    preds_map: dict[tuple[int, pd.Timestamp], float] = {}
    working_df = hist_tail.copy()

    for f_dt in future_dates:
        step_rows = future_sorted[future_sorted["Date"] == f_dt].copy()
        combined = pd.concat([working_df, step_rows], ignore_index=True)
        combined = add_calendar_and_holiday_indicators(combined)
        feat_combined = compute_lag_features_per_store(combined)
        step_feat = feat_combined[feat_combined["Date"] == f_dt].sort_values("Store")

        pred_target = model.predict(step_feat[FEATURE_COLUMNS_MODEL])
        if target_mode == "yoy_residual":
            log_pred = np.clip(pred_target, -0.75, 0.75) + step_feat["log_lag_52"].to_numpy()
        else:
            log_pred = pred_target
        sales_pred = np.clip(np.expm1(log_pred), 1000.0, None)

        step_rows = step_rows.sort_values("Store").copy()
        step_rows["Weekly_Sales"] = sales_pred
        for store_id, val in zip(step_rows["Store"], sales_pred):
            preds_map[(int(store_id), f_dt)] = float(val)

        working_df = pd.concat([working_df, step_rows], ignore_index=True)

    ordered_preds = np.asarray(
        [preds_map[(int(r.Store), r.Date)] for r in future_df.itertuples(index=False)],
        dtype=float,
    )
    return ordered_preds, model


def _model_registry() -> dict[str, dict[str, Any]]:
    """Define candidate statistical, linear, and tree-ensemble forecasters."""
    return {
        "Seasonal_Naive_52w": {"type": "stat", "fn": _predict_seasonal_naive},
        "Drift_Seasonal_52w": {"type": "stat", "fn": _predict_drift_adjusted_seasonal},
        "Holt_Winters_ETS": {"type": "stat", "fn": _predict_holt_winters_per_store},
        "Ridge_YoY_Panel": {
            "type": "ml",
            "mode": "yoy_residual",
            "factory": lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("reg", Ridge(alpha=25.0)),
                ]
            ),
        },
        "HistGBR_YoY_Panel": {
            "type": "ml",
            "mode": "yoy_residual",
            "factory": lambda: HistGradientBoostingRegressor(
                max_iter=260,
                learning_rate=0.045,
                max_depth=5,
                min_samples_leaf=20,
                l2_regularization=1.5,
                random_state=RANDOM_STATE,
            ),
        },
        "XGBoost_YoY_Panel": {
            "type": "ml",
            "mode": "yoy_residual",
            "factory": lambda: XGBRegressor(
                n_estimators=320,
                learning_rate=0.04,
                max_depth=5,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.5,
                reg_lambda=2.0,
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
        },
        "ExtraTrees_YoY_Panel": {
            "type": "ml",
            "mode": "yoy_residual",
            "factory": lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "reg",
                        ExtraTreesRegressor(
                            n_estimators=220,
                            max_depth=14,
                            min_samples_leaf=5,
                            random_state=RANDOM_STATE,
                            n_jobs=4,
                        ),
                    ),
                ]
            ),
        },
        "XGBoost_LogLevel": {
            "type": "ml",
            "mode": "log_level",
            "factory": lambda: XGBRegressor(
                n_estimators=350,
                learning_rate=0.045,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
        },
    }


def _run_model_once(model_name: str, spec: dict[str, Any], train_df: pd.DataFrame, future_df: pd.DataFrame) -> tuple[np.ndarray, Any]:
    if spec["type"] == "stat":
        return spec["fn"](train_df, future_df), None
    return _fit_and_predict_global_ml(
        train_df, future_df, estimator_factory=spec["factory"], target_mode=spec["mode"]
    )


def run_rolling_cv_and_forecast(
    clean_df: pd.DataFrame,
    horizon: int = FORECAST_HORIZON_WEEKS,
    save_artifacts: bool = True,
) -> ForecastBundle:
    """Run 4-fold leak-free rolling-origin CV (12w each), build ensemble, and forecast next 12 weeks."""
    df = clean_df.sort_values(["Store", "Date"]).reset_index(drop=True)
    all_dates = sorted(df["Date"].unique())
    n_dates = len(all_dates)
    if n_dates < 143:
        raise ValueError(f"Expected >= 143 weeks, got {n_dates}")

    # 4 non-overlapping 12-week rolling origins covering Q4 holiday mirror + 2012 Q1/Q2/Q3
    cutoffs = [
        all_dates[90],   # 2011-10-28 -> tests Nov 2011 - Jan 2012 (Q4 Holiday Mirror!)
        all_dates[104],  # 2012-02-03 -> tests Feb - Apr 2012
        all_dates[117],  # 2012-05-04 -> tests May - Jul 2012
        all_dates[130],  # 2012-08-03 -> tests Aug - Oct 2012 (Latest 12w holdout)
    ]

    registry = _model_registry()
    oof_records: list[pd.DataFrame] = []
    fold_metric_rows: list[dict[str, Any]] = []

    for fold_idx, cutoff in enumerate(cutoffs, start=1):
        cutoff_pos = all_dates.index(cutoff)
        test_dates = all_dates[cutoff_pos + 1 : cutoff_pos + 1 + horizon]
        train_fold = df[df["Date"] <= cutoff].copy()
        test_truth = df[df["Date"].isin(test_dates)].sort_values(["Store", "Date"]).reset_index(drop=True)

        # Build leak-free future exogenous features using strictly <= cutoff data
        future_exog = build_future_exogenous_frame(train_fold, horizon=horizon)
        # Align exact dates
        future_exog = future_exog.sort_values(["Store", "Date"]).reset_index(drop=True)

        fold_df = test_truth[["Store", "Date", "Weekly_Sales", "Holiday_Flag", "Holiday_Event"]].copy()
        fold_df["Fold"] = fold_idx
        fold_df["Horizon_Week"] = (
            fold_df.groupby("Store").cumcount() + 1
        )

        for model_name, spec in registry.items():
            preds, _ = _run_model_once(model_name, spec, train_fold, future_exog)
            fold_df[f"pred_{model_name}"] = preds
            m = compute_metrics(test_truth["Weekly_Sales"].to_numpy(), preds)
            fold_metric_rows.append({"Fold": fold_idx, "Cutoff": str(pd.Timestamp(cutoff).date()), "Model": model_name, **m})

        oof_records.append(fold_df)

    oof_df = pd.concat(oof_records, ignore_index=True)

    # Identify top diverse individual models by overall OOF WAPE for Weighted Ensemble
    ind_scores = {}
    for model_name in registry:
        m = compute_metrics(oof_df["Weekly_Sales"].to_numpy(), oof_df[f"pred_{model_name}"].to_numpy())
        ind_scores[model_name] = m["WAPE_Pct"]

    # Build top-3 inverse-WAPE^2 ensemble excluding pure naive baseline
    eligible = [m for m in registry if m != "Seasonal_Naive_52w"]
    top3 = sorted(eligible, key=lambda name: ind_scores[name])[:3]
    inv_sq = np.array([1.0 / (ind_scores[m] ** 2) for m in top3])
    weights_arr = inv_sq / inv_sq.sum()
    ensemble_weights = {m: round(float(w), 4) for m, w in zip(top3, weights_arr)}

    oof_df["pred_Weighted_Ensemble"] = sum(
        oof_df[f"pred_{m}"] * w for m, w in ensemble_weights.items()
    )
    for fold_idx, grp in oof_df.groupby("Fold"):
        m = compute_metrics(grp["Weekly_Sales"].to_numpy(), grp["pred_Weighted_Ensemble"].to_numpy())
        fold_metric_rows.append(
            {
                "Fold": int(fold_idx),
                "Cutoff": str(pd.Timestamp(cutoffs[int(fold_idx) - 1]).date()),
                "Model": "Weighted_Ensemble",
                **m,
            }
        )

    all_model_names = list(registry.keys()) + ["Weighted_Ensemble"]
    bench_rows = []
    for model_name in all_model_names:
        m = compute_metrics(oof_df["Weekly_Sales"].to_numpy(), oof_df[f"pred_{model_name}"].to_numpy())
        q4_grp = oof_df[oof_df["Fold"] == 1]
        m_q4 = compute_metrics(q4_grp["Weekly_Sales"].to_numpy(), q4_grp[f"pred_{model_name}"].to_numpy())
        bench_rows.append(
            {
                "Model": model_name,
                **m,
                "Q4_Holiday_Fold_WAPE_Pct": m_q4["WAPE_Pct"],
                "Q4_Holiday_Fold_RMSE": m_q4["RMSE"],
            }
        )

    benchmark_df = pd.DataFrame(bench_rows).sort_values("WAPE_Pct").reset_index(drop=True)
    fold_metrics_df = pd.DataFrame(fold_metric_rows)
    best_model_name = str(benchmark_df.iloc[0]["Model"])
    best_pred_col = f"pred_{best_model_name}"

    # Per-store OOF accuracy for best model
    store_acc_rows = []
    for store_id, grp in oof_df.groupby("Store"):
        m = compute_metrics(grp["Weekly_Sales"].to_numpy(), grp[best_pred_col].to_numpy())
        store_acc_rows.append({"Store": int(store_id), **m})
    store_accuracy_df = pd.DataFrame(store_acc_rows).sort_values("WAPE_Pct").reset_index(drop=True)

    # Calibrate empirical horizon-specific relative error quantiles for 80% & 95% intervals
    oof_df["rel_err"] = (oof_df["Weekly_Sales"] - oof_df[best_pred_col]) / oof_df[best_pred_col]
    resid_quantiles: dict[int, dict[str, float]] = {}
    for h_wk, grp in oof_df.groupby("Horizon_Week"):
        errs = grp["rel_err"].to_numpy()
        resid_quantiles[int(h_wk)] = {
            "q025": min(0.0, float(np.quantile(errs, 0.025))),
            "q10": min(0.0, float(np.quantile(errs, 0.10))),
            "q90": max(0.0, float(np.quantile(errs, 0.90))),
            "q975": max(0.0, float(np.quantile(errs, 0.975))),
        }

    # Final refit on 100% of historical data (143 weeks) and forecast next 12 weeks (Nov 2012 - Jan 2013)
    future_horizon_df = build_future_exogenous_frame(df, horizon=horizon)
    future_horizon_df["Horizon_Week"] = future_horizon_df.groupby("Store").cumcount() + 1

    fitted_models: dict[str, Any] = {}
    component_models = list(ensemble_weights.keys()) if best_model_name == "Weighted_Ensemble" else [best_model_name]
    # Also train baseline models if needed for comparison
    for m_name in set(component_models) | {"Seasonal_Naive_52w", "Drift_Seasonal_52w"}:
        preds, fitted_obj = _run_model_once(m_name, registry[m_name], df, future_horizon_df)
        future_horizon_df[f"pred_{m_name}"] = preds
        if fitted_obj is not None:
            fitted_models[m_name] = fitted_obj

    if best_model_name == "Weighted_Ensemble":
        future_horizon_df["Predicted_Weekly_Sales"] = sum(
            future_horizon_df[f"pred_{m}"] * w for m, w in ensemble_weights.items()
        )
    else:
        future_horizon_df["Predicted_Weekly_Sales"] = future_horizon_df[f"pred_{best_model_name}"]

    # Apply calibrated empirical prediction intervals
    future_horizon_df["PI_80_Lower"] = [
        max(0.0, pred * (1.0 + resid_quantiles[h]["q10"]))
        for pred, h in zip(future_horizon_df["Predicted_Weekly_Sales"], future_horizon_df["Horizon_Week"])
    ]
    future_horizon_df["PI_80_Upper"] = [
        pred * (1.0 + resid_quantiles[h]["q90"])
        for pred, h in zip(future_horizon_df["Predicted_Weekly_Sales"], future_horizon_df["Horizon_Week"])
    ]
    future_horizon_df["PI_95_Lower"] = [
        max(0.0, pred * (1.0 + resid_quantiles[h]["q025"]))
        for pred, h in zip(future_horizon_df["Predicted_Weekly_Sales"], future_horizon_df["Horizon_Week"])
    ]
    future_horizon_df["PI_95_Upper"] = [
        pred * (1.0 + resid_quantiles[h]["q975"])
        for pred, h in zip(future_horizon_df["Predicted_Weekly_Sales"], future_horizon_df["Horizon_Week"])
    ]
    future_horizon_df["Model_Used"] = best_model_name

    # Keep clean output columns
    cols_keep = [
        "Store",
        "Date",
        "Horizon_Week",
        "Holiday_Flag",
        "Holiday_Event",
        "Temperature",
        "Fuel_Price",
        "CPI",
        "Unemployment",
        "Predicted_Weekly_Sales",
        "PI_80_Lower",
        "PI_80_Upper",
        "PI_95_Lower",
        "PI_95_Upper",
        "pred_Seasonal_Naive_52w",
        "pred_Drift_Seasonal_52w",
        "Model_Used",
    ]
    future_out = future_horizon_df[cols_keep].sort_values(["Store", "Date"]).reset_index(drop=True)

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "best_model_name": best_model_name,
                "ensemble_weights": ensemble_weights,
                "fitted_models": fitted_models,
                "residual_quantiles_by_horizon": resid_quantiles,
                "feature_columns": FEATURE_COLUMNS_MODEL,
            },
            MODELS_DIR / "walmart_forecaster_bundle.joblib",
        )

    return ForecastBundle(
        benchmark_metrics=benchmark_df,
        fold_metrics=fold_metrics_df,
        store_accuracy=store_accuracy_df,
        future_forecasts=future_out,
        oof_predictions=oof_df,
        best_model_name=best_model_name,
        ensemble_weights=ensemble_weights,
        residual_quantiles_by_horizon=resid_quantiles,
    )
