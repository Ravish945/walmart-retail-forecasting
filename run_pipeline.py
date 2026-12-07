"""End-to-end execution script for the Walmart Retail Analytics & Forecasting pipeline."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from walmart_analytics.config import (
    BACKTEST_METRICS_PATH,
    FORECAST_OUTPUT_PATH,
    INSIGHTS_JSON_PATH,
    OUTPUTS_DIR,
    STORE_METRICS_PATH,
    PipelineConfig,
    ensure_directories,
)
from walmart_analytics.data import prepare_clean_dataset
from walmart_analytics.eda import generate_all_eda_figures
from walmart_analytics.forecasting import run_rolling_cv_and_forecast
from walmart_analytics.reporting import (
    plot_backtest_validation,
    plot_chain_and_store_forecasts,
    plot_model_benchmark,
    write_executive_summary,
)
from walmart_analytics.stats_analysis import run_statistical_analysis


def run_all(config: PipelineConfig | None = None) -> dict[str, Path]:
    """Execute data preparation, statistical analysis, EDA plots, forecasting, and exports."""
    config = config or PipelineConfig()
    t0 = time.time()
    ensure_directories()

    print("[1/5] Loading, cleaning, and auditing dataset...")
    clean_df, quality_report = prepare_clean_dataset(
        csv_path=config.raw_csv_path,
        iqr_multiplier=config.outlier_iqr_multiplier,
        save_processed=True,
    )

    print("[2/5] Running statistical hypothesis tests (Questions 1a-1f)...")
    insights = run_statistical_analysis(clean_df, alpha=config.significance_alpha)
    payload = {
        "data_quality": quality_report.to_dict(),
        "statistical_insights": insights.summary_json,
    }
    INSIGHTS_JSON_PATH.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # Export detailed per-store statistical tables
    insights.store_performance_table.to_csv(OUTPUTS_DIR / "store_performance_rankings.csv", index=False)
    insights.unemployment_store_table.to_csv(OUTPUTS_DIR / "store_unemployment_impact.csv", index=False)
    insights.cpi_store_table.to_csv(OUTPUTS_DIR / "store_cpi_impact.csv", index=False)
    insights.temperature_store_table.to_csv(OUTPUTS_DIR / "store_temperature_impact.csv", index=False)
    insights.seasonal_monthly_table.to_csv(OUTPUTS_DIR / "seasonal_monthly_summary.csv", index=False)
    insights.seasonal_holiday_table.to_csv(OUTPUTS_DIR / "seasonal_holiday_summary.csv", index=False)

    print("[3/5] Generating publication-quality EDA & statistical figures...")
    eda_paths = generate_all_eda_figures(clean_df, insights)

    print("[4/5] Running 4-fold rolling-origin backtesting & 12-week multi-store forecasting...")
    bundle = run_rolling_cv_and_forecast(
        clean_df, horizon=config.forecast_horizon, save_artifacts=True
    )
    bundle.benchmark_metrics.to_csv(BACKTEST_METRICS_PATH, index=False)
    bundle.fold_metrics.to_csv(OUTPUTS_DIR / "fold_benchmark_metrics.csv", index=False)
    bundle.store_accuracy.to_csv(STORE_METRICS_PATH, index=False)
    bundle.future_forecasts.to_csv(FORECAST_OUTPUT_PATH, index=False)
    bundle.oof_predictions.to_csv(OUTPUTS_DIR / "oof_backtest_predictions.csv", index=False)

    print("[5/5] Generating forecast charts and executive report...")
    fc_paths = [
        plot_model_benchmark(bundle),
        plot_chain_and_store_forecasts(clean_df, bundle),
        plot_backtest_validation(bundle),
    ]
    report_path = write_executive_summary(quality_report, insights, bundle)

    elapsed = time.time() - t0
    print(f"Pipeline completed cleanly in {elapsed:.1f}s.")
    print(f"Best Forecasting Model: {bundle.best_model_name} | Weights: {bundle.ensemble_weights}")
    print(f"4-Fold WAPE: {bundle.benchmark_metrics.iloc[0]['WAPE_Pct']:.2f}% | R2: {bundle.benchmark_metrics.iloc[0]['R2']:.4f}")
    return {
        "insights_json": INSIGHTS_JSON_PATH,
        "forecasts_csv": FORECAST_OUTPUT_PATH,
        "benchmark_csv": BACKTEST_METRICS_PATH,
        "executive_report": report_path,
        "figures_count": len(eda_paths) + len(fc_paths),
    }


if __name__ == "__main__":
    run_all()
