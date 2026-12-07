"""Generate and execute the full Walmart Capstone Jupyter Notebook."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("IPYTHONDIR", "/tmp/ipython")
os.environ.setdefault("JUPYTER_RUNTIME_DIR", "/tmp/jupyter_runtime")
os.environ.setdefault("JUPYTER_DATA_DIR", "/tmp/jupyter_data")
os.environ.setdefault("JUPYTER_CONFIG_DIR", "/tmp/jupyter_config")

import nbformat as nbf
from nbclient import NotebookClient

from walmart_analytics.config import NOTEBOOKS_DIR


def _ensure_venv_kernelspec() -> str:
    """Register a local kernelspec pointing directly to .venv/bin/python."""
    kernel_dir = Path(os.environ["JUPYTER_DATA_DIR"]) / "kernels" / "walmart_venv"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    spec = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3 (.venv)",
        "language": "python",
    }
    (kernel_dir / "kernel.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return "walmart_venv"


def create_and_execute_notebook() -> Path:
    """Create a well-structured Jupyter notebook and execute every cell end-to-end."""
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Walmart Retail Analytics & 12-Week Multi-Store Sales Forecasting

**Executive Capstone Deliverable**

This notebook answers all business analytics requirements (**1a–1f**) and builds a multi-model, rolling-origin validated **12-week predictive forecasting system** across all **45 Walmart stores** (`Nov 2, 2012 – Jan 18, 2013`).

### Key Engineering Improvements Over Naive Implementations
1. **Strict Chronological `DD-MM-YYYY` Parsing**: Fixes date-ordering corruption (`05-02-2010` = Feb 5, 2010, not May 2) and verifies a contiguous 143-week Friday panel (`6,435` rows, `0` gaps).
2. **Holiday-Aware Outlier Diagnostics**: Distinguishes legitimate Q4 festive demand surges (Thanksgiving & Pre-Christmas) from data anomalies so holiday spikes are preserved rather than clipped.
3. **Panel Fixed-Effects & FDR Multiple-Testing Control**: Separates spurious cross-store / seasonal confounding (e.g., cold weather coinciding with Q4 holidays, regional CPI Simpson's paradox) from true within-store effects.
4. **Leak-Free 4-Fold Rolling-Origin Cross-Validation**: Tests 9 statistical & ML models (including a Q4 Holiday Mirror Fold) and generates calibrated 80% and 95% prediction intervals for all 45 stores × 12 weeks."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from walmart_analytics.config import (
    BACKTEST_METRICS_PATH,
    FIGURES_DIR,
    FORECAST_OUTPUT_PATH,
    INSIGHTS_JSON_PATH,
    OUTPUTS_DIR,
    RAW_CSV_PATH,
)
from walmart_analytics.data import prepare_clean_dataset
from walmart_analytics.stats_analysis import run_statistical_analysis

pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", "{:,.2f}".format)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Data Ingestion, Missing Values & Outlier Diagnostics"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """clean_df, quality_report = prepare_clean_dataset(RAW_CSV_PATH, save_processed=False)
print(f"Dataset Shape: {clean_df.shape[0]:,} rows x {clean_df.shape[1]} columns")
print(f"Stores: {quality_report.n_stores} | Span: {quality_report.date_start} -> {quality_report.date_end}")
print("Missing Values Before:", quality_report.missing_counts_before)
print("Duplicate (Store, Date):", quality_report.duplicate_store_date_rows)
print("Store-Level Sales Outliers:", json.dumps(quality_report.store_level_sales_outliers, indent=2))
clean_df.head()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """display(Image(filename=str(FIGURES_DIR / "01_data_quality_and_outliers.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Statistical Insights & Hypothesis Testing (Questions 1a–1f)

Let's execute our comprehensive statistical module covering store-level regressions, Benjamini-Hochberg FDR multiple-testing correction, STL seasonal decomposition, and Welch/Mann-Whitney significance tests."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """insights = run_statistical_analysis(clean_df)
s = insights.summary_json"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """### 1a. Unemployment Rate Impact & Hardest-Hit Stores"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """print(json.dumps(s["q1a_unemployment_impact"], indent=2))
display(
    insights.unemployment_store_table[
        ["Store", "Mean_Weekly_Sales", "Pearson_r", "Pearson_FDR_q", "OLS_Slope_Per_1Pct", "Pct_Sales_Change_Per_1Pct_Unemp", "Impact_Direction"]
    ].head(12)
)
display(Image(filename=str(FIGURES_DIR / "02_unemployment_impact.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """### 1b. Seasonal Trends — When and Why?"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """print(json.dumps(s["q1b_seasonality"], indent=2))
display(insights.seasonal_monthly_table)
display(insights.seasonal_holiday_table)
display(Image(filename=str(FIGURES_DIR / "03_seasonal_trends_and_holidays.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """### 1c. Does Temperature Affect Weekly Sales?"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """print(json.dumps(s["q1c_temperature_effect"], indent=2))
display(insights.temperature_bin_table)
display(Image(filename=str(FIGURES_DIR / "04_temperature_effect.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """### 1d. How Does Consumer Price Index (CPI) Affect Various Stores?"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """print(json.dumps(s["q1d_cpi_effect"], indent=2))
display(insights.cpi_store_table[["Store", "Mean_CPI", "Pearson_r", "Pearson_FDR_q", "OLS_Slope_Per_1CPI", "CPI_Effect_Category"]].head(10))
display(insights.cpi_store_table[["Store", "Mean_CPI", "Pearson_r", "Pearson_FDR_q", "OLS_Slope_Per_1CPI", "CPI_Effect_Category"]].tail(8))
display(Image(filename=str(FIGURES_DIR / "05_cpi_store_effects.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """### 1e & 1f. Top Performing Stores, Worst Performing Store & Gap Significance"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """print("Top Performing Stores:")
display(insights.store_performance_table.head(10))
print("Bottom Performing Stores:")
display(insights.store_performance_table.tail(5))
print("Significance Test Summary (Top vs Worst Store):")
print(json.dumps(s["q1f_worst_store_and_significance"], indent=2))
display(Image(filename=str(FIGURES_DIR / "06_store_performance_and_gap.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Predictive Modeling Benchmark & 12-Week Sales Forecasts (`Nov 2012 – Jan 2013`)

We evaluate 9 forecasting models across **4 non-overlapping 12-week rolling origins** (2,160 out-of-sample store-weeks), including **Fold 1 (`Nov 2011 – Jan 2012`)** which directly mirrors the target Q4 Thanksgiving & Christmas season."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """benchmark_df = pd.read_csv(BACKTEST_METRICS_PATH)
store_acc_df = pd.read_csv(OUTPUTS_DIR / "store_forecast_accuracy.csv")
forecasts_df = pd.read_csv(FORECAST_OUTPUT_PATH, parse_dates=["Date"])

display(benchmark_df)
display(Image(filename=str(FIGURES_DIR / "07_model_benchmark_cv.png")))
display(Image(filename=str(FIGURES_DIR / "09_backtest_actual_vs_predicted.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """### Final 12-Week Store Forecasts & Confidence Intervals"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """print(f"Total Forecast Rows: {len(forecasts_df)} ({forecasts_df['Store'].nunique()} stores x {forecasts_df['Horizon_Week'].nunique()} weeks)")
print(f"Projected 12-Week Chain Revenue: ${forecasts_df['Predicted_Weekly_Sales'].sum():,.2f}")

chain_schedule = (
    forecasts_df.groupby(["Horizon_Week", "Date", "Holiday_Event"], as_index=False)[
        ["Predicted_Weekly_Sales", "PI_80_Lower", "PI_80_Upper", "PI_95_Lower", "PI_95_Upper"]
    ]
    .sum()
    .sort_values("Horizon_Week")
)
display(chain_schedule)
display(Image(filename=str(FIGURES_DIR / "08_forecast_chain_and_sample_stores.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Sample Store Forecasts: Top Store (#20) and Worst-Volume Store (#33)
display(
    forecasts_df[forecasts_df["Store"].isin([20, 33])][
        ["Store", "Horizon_Week", "Date", "Holiday_Event", "Predicted_Weekly_Sales", "PI_80_Lower", "PI_80_Upper"]
    ]
)"""
        )
    )

    kernel_name = _ensure_venv_kernelspec()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }

    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = NOTEBOOKS_DIR / "walmart_capstone_analysis.ipynb"
    nbf.write(nb, nb_path)

    client = NotebookClient(
        nb,
        timeout=180,
        kernel_name=kernel_name,
        resources={"metadata": {"path": str(NOTEBOOKS_DIR)}},
    )
    client.execute()
    nbf.write(nb, nb_path)
    return nb_path


if __name__ == "__main__":
    out = create_and_execute_notebook()
    print(f"Executed notebook saved to: {out}")
