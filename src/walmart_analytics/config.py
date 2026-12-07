"""Centralized configuration, paths, and domain constants for the Walmart project."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

RAW_CSV_PATH = DATA_RAW_DIR / "walmart.csv"
CLEAN_DATA_PATH = DATA_PROCESSED_DIR / "walmart_clean.parquet"
FORECAST_OUTPUT_PATH = OUTPUTS_DIR / "store_12_week_forecasts.csv"
BACKTEST_METRICS_PATH = OUTPUTS_DIR / "model_benchmark_metrics.csv"
STORE_METRICS_PATH = OUTPUTS_DIR / "store_forecast_accuracy.csv"
INSIGHTS_JSON_PATH = OUTPUTS_DIR / "statistical_insights.json"

FORECAST_HORIZON_WEEKS = 12
SEASONAL_PERIOD_WEEKS = 52
RANDOM_STATE = 42

# Known Walmart Retail Holiday Weeks in the dataset & forecast horizon (Nov 2012 - Jan 2013)
HOLIDAY_EVENT_DATES: dict[str, list[date]] = {
    "Super Bowl": [
        date(2010, 2, 12),
        date(2011, 2, 11),
        date(2012, 2, 10),
        date(2013, 2, 8),
    ],
    "Labor Day": [
        date(2010, 9, 10),
        date(2011, 9, 9),
        date(2012, 9, 7),
        date(2013, 9, 6),
    ],
    "Thanksgiving": [
        date(2010, 11, 26),
        date(2011, 11, 25),
        date(2012, 11, 23),
        date(2013, 11, 29),
    ],
    "Christmas": [
        date(2010, 12, 31),
        date(2011, 12, 30),
        date(2012, 12, 28),
        date(2013, 12, 27),
    ],
}

FEATURE_COLUMNS = [
    "Store",
    "Date",
    "Weekly_Sales",
    "Holiday_Flag",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
]


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration parameters for running the end-to-end analytics pipeline."""

    raw_csv_path: Path = RAW_CSV_PATH
    forecast_horizon: int = FORECAST_HORIZON_WEEKS
    seasonal_period: int = SEASONAL_PERIOD_WEEKS
    random_state: int = RANDOM_STATE
    outlier_iqr_multiplier: float = 1.5
    significance_alpha: float = 0.05


def ensure_directories() -> None:
    """Ensure all output, model, processed data, and report directories exist."""
    for path in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        NOTEBOOKS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
