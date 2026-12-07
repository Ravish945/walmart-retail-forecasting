<div align="center">

# Walmart Retail Analytics & 12-Week Multi-Store Sales Forecasting

**End-to-end statistical diagnostics, macroeconomic sensitivity analysis, interactive Streamlit intelligence dashboard, and rolling-origin validated 12-week demand forecasting across 45 Walmart stores.**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Forecasting](https://img.shields.io/badge/Forecasting-XGBoost%20%7C%20ETS%20%7C%20Ensemble-2A9D8F)](outputs/model_benchmark_metrics.csv)
[![Out-of-Sample WAPE](https://img.shields.io/badge/4--Fold%20WAPE-4.25%25%20%7C%20R%C2%B2%200.9843-0071CE)](outputs/model_benchmark_metrics.csv)
[![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)](app/streamlit_app.py)
[![Tests](https://img.shields.io/badge/Tests-7%2F7%20Passing-2EA44F)](tests/test_pipeline.py)
[![Ruff](https://img.shields.io/badge/Lint-Ruff%20Clean-46A2F1)](pyproject.toml)

[Problem & Dataset](#problem--dataset) · [Engineering Highlights](#engineering-highlights) · [Statistical Findings (1a–1f)](#statistical-findings-questions-1a1f) · [12-Week Forecasting](#12-week-predictive-forecasting) · [Visualizations](#visualizations) · [Quickstart](#quickstart)

</div>

---

## Problem & Dataset

Multi-outlet retail chains face recurring inventory mismatches—overstocking slow weeks while running out of stock during holiday surges and regional macroeconomic shifts. This project delivers both **diagnostic retail analytics** and **store-level 12-week demand forecasts** on `walmart.csv`.

- **Dataset Scope**: **6,435 store-weeks** across **45 stores** and **143 contiguous Fridays** (`2010-02-05` to `2012-10-26`)
- **Completeness**: **0 missing values**, **0 duplicate `(Store, Date)` rows**, and **0 non-positive sales records**

| Feature | Type | Description | Range / Notes |
|---|---|---|---|
| `Store` | `int` | Store identifier | Stores `1`–`45` (143 weeks each) |
| `Date` | `date` | Week-ending Friday (`DD-MM-YYYY` raw) | `2010-02-05` → `2012-10-26` |
| `Weekly_Sales` | `float` | Weekly revenue for the store | `$209,986` – `$3,818,686` (Mean `$1.05M`) |
| `Holiday_Flag` | `int` | Major US holiday week flag (`1` / `0`) | Super Bowl, Labor Day, Thanksgiving, Christmas |
| `Temperature` | `float` | Regional temperature on sale date (°F) | `-2.06°F` – `100.14°F` |
| `Fuel_Price` | `float` | Regional fuel cost ($/gallon) | `$2.47` – `$4.47` |
| `CPI` | `float` | Regional Consumer Price Index | `126.06` – `227.23` |
| `Unemployment` | `float` | Regional unemployment rate (%) | `3.88%` – `14.31%` |

---

## Engineering Highlights

1. **Strict Chronological Date Parsing (`DD-MM-YYYY`)**: Explicitly enforces `format="%d-%m-%Y"` during ingestion (`data.py`), preventing chronological scrambling where dates like `05-02-2010` are misparsed as May 2 instead of February 5.
2. **Holiday-Aware Outlier Handling**: Separates legitimate Q4 festive surges from non-holiday anomalies. Out of 300 store-level IQR outliers (`Weekly_Sales`), **193 occur during Thanksgiving and Pre-Christmas weeks** (`Dec 17–24`), so festive peaks are preserved rather than clipped.
3. **Confounding Control & Multiple-Testing Rigor**: Pairs store-level regressions and **Benjamini-Hochberg FDR correction** (`q < 0.05`) with **fixed-effects panel regressions** (`C(Store) + C(Month) + Is_Festive_Peak`) to distinguish genuine macro sensitivity from seasonal or regional confounding.
4. **Leak-Free Rolling-Origin Cross-Validation**: Evaluates **9 models** across **4 non-overlapping 12-week origins** (`2,160` out-of-sample store-weeks), including a **Q4 Holiday Mirror Fold (`Nov 2011 – Jan 2012`)** matching the target horizon (`Nov 2012 – Jan 2013`), with exogenous weather/macro inputs projected strictly from `<= cutoff` history.
5. **YoY Residual Tree Modeling & Conformal Prediction Intervals**: Predicts year-over-year log multipliers relative to `lag_52` (allowing tree ensembles to preserve holiday highs cleanly even for fast-growing stores) and calibrates **80% and 95% prediction intervals** from empirical out-of-sample horizon residuals.

---

## Statistical Findings (Questions 1a–1f)

| Question | Finding & Statistical Evidence |
|---|---|
| **1a. Unemployment Impact** | **Significant negative effect.** Panel fixed-effects slope is **`-$28,335.50/week` per +1.0pp unemployment** (`p = 3.85e-34`; pooled `r = -0.1062`, `p = 1.34e-17`). Across individual outlets, **11 of 45 stores** show significant negative impact (FDR `q < 0.05`), led by **Store 38** (`r = -0.785`, `-7.21%/pp`), **Store 44** (`r = -0.780`, `-6.66%/pp`), **Store 39** (`r = -0.385`, `-8.21%/pp`), **Store 42** (`r = -0.356`, `-3.82%/pp`), and **Store 41** (`r = -0.351`, `-13.10%/pp`). |
| **1b. Seasonal Trends** | **Pronounced Q4 seasonality.** STL decomposition yields seasonal strength **`0.9918`** (monthly Kruskal-Wallis `H = 59.00`, `p = 1.42e-08`). **December peaks at `+22.44%`** above annual average—driven by **ISO Week 51** (Pre-Christmas rush, `+58.4%` vs regular weeks) and **ISO Week 47** (Thanksgiving / Black Friday, `+43.2%`)—while **January troughs at `-11.76%`** post-holiday. Flagged holiday weeks lift sales `+7.84%` overall (Welch `t = 2.68`, `p = 0.0076`). |
| **1c. Temperature Effect** | **Apparent negative correlation is largely holiday confounding.** Unadjusted pooled correlation (`r = -0.0638`, `p = 3.01e-07`) reflects cold-weather Q4 holidays (`18.7%` holiday share below `35°F` vs `4.3%` above `75°F`). Controlling for Store and Month reduces FDR-significant stores from **19 to 1**, uncovering a mild **inverted-U weather curve** (`+$3,840/°F`, `-28.49/°F²`, `p = 1.77e-08`) peaking near `~67°F`. |
| **1d. CPI Impact** | **Divergent store-level effects masked by Simpson's paradox.** Pooled correlation (`r = -0.0726`) is negative because high-CPI regions contain smaller stores, whereas within-store fixed effects average **`+$3,263.54/week` per +1 CPI** (`p = 1.33e-13`). Per-store tests (FDR `q < 0.05`) reveal **14 stores** with positive CPI co-movement (Stores 38, 44, 39, 41, 42) and **7 stores** with significant negative correlation (**Store 36** `r = -0.915`, **Store 35** `r = -0.424`, **Store 14** `r = -0.420`). |
| **1e. Top Performing Stores** | **#1 Store 20** (`$301.40M` total, `$2,107,677/wk`), followed by **Store 4** (`$299.54M`, `+14.54%` matched 2010–2012 growth), **Store 14** (`$289.00M`, `-14.98%` decline), **Store 13** (`$286.52M`), and **Store 2** (`$275.38M`). Most consistent outlet: **Store 37** (`CV = 4.21%`). |
| **1f. Worst Store & Gap** | **Worst Store: Store 33** (`$37.16M` total, `$259,862/wk`). Store 20 generates **8.11×** Store 33's sales—a **`+$264.24M` cumulative gap** (`$1,847,815/wk`, 95% CI `[+$1,802,038, +$1,893,592]`; **Welch `t = 79.78`, `p = 3.52e-121`**; Mann-Whitney `p = 2.11e-48`; **Cohen's `d = 9.44`**; 45-store ANOVA `F = 1,613.30`). |

### Actionable Retail Recommendations
- **Pre-allocate Q4 Safety Stock**: Increase inventory buffers ahead of Thanksgiving (`2012-11-23`) and Pre-Christmas Peak (`2012-12-21`), then taper orders aggressively entering early January (`2013-01-04`) to minimize post-holiday markdowns.
- **Prioritize Tier-1 & Declining Flagships**: Focus automated replenishment SLAs on Top-5 high-volume stores (`20, 4, 14, 13, 2`) while auditing margin/traffic erosion at **Store 14 (`-14.98%` YoY)** and **Store 36 (`-31.56%` YoY)**.
- **Deploy Regional Macro Triggers**: Pair unemployment-sensitive stores (`38, 44, 39, 41, 42`) and CPI-negative stores (`36, 35, 14`) with value-oriented promotional bundles during local labor or price pressures.

---

## 12-Week Predictive Forecasting

Candidate models were benchmarked across **4 non-overlapping 12-week rolling origins** (`2,160` out-of-sample store-week forecasts) before refitting on all 143 weeks to forecast **`2012-11-02` through `2013-01-18`** (540 predictions across all 45 stores).

| Model | Overall WAPE | Overall MAPE | RMSE | MAE | R² | Q4 Holiday Fold WAPE |
|---|---:|---:|---:|---:|---:|---:|
| **`Weighted_Ensemble`** *(Production)* | **4.25%** | **4.21%** | **$72,713** | **$45,642** | **0.9843** | **4.98%** |
| `Drift_Seasonal_52w` | 4.45% | 4.43% | $75,851 | $47,714 | 0.9829 | 5.19% |
| `Holt_Winters_ETS` | 4.47% | 4.37% | $75,033 | $48,010 | 0.9832 | 5.19% |
| `XGBoost_YoY_Panel` | 4.81% | 4.80% | $81,124 | $51,662 | 0.9804 | 4.98% |
| `ExtraTrees_YoY_Panel` | 4.84% | 4.78% | $82,114 | $51,894 | 0.9799 | 5.34% |
| `HistGBR_YoY_Panel` | 4.99% | 5.00% | $83,920 | $53,598 | 0.9790 | 5.62% |
| `Seasonal_Naive_52w` | 5.68% | 6.06% | $89,543 | $60,899 | 0.9761 | 5.65% |
| `Ridge_YoY_Panel` | 6.46% | 6.06% | $119,401 | $69,332 | 0.9576 | 12.20% |
| `XGBoost_LogLevel` | 6.69% | 5.88% | $149,937 | $71,772 | 0.9331 | 12.37% |

- **Ensemble Weights**: `Drift_Seasonal_52w` (`0.3520`), `Holt_Winters_ETS` (`0.3477`), `XGBoost_YoY_Panel` (`0.3003`).
- **Projected 12-Week Chain Revenue (`Nov 2, 2012 – Jan 18, 2013`)**: **`$636,538,354`**, peaking in Pre-Christmas Week (`2012-12-21`) at **`$77,750,135`**.
- **Full Outputs**: Exported with 80% and 95% confidence bounds in [`outputs/store_12_week_forecasts.csv`](outputs/store_12_week_forecasts.csv).

---

## Visualizations

### Seasonal Trends & Holiday Lift (Q1b)
![Seasonal Trends and Holidays](reports/figures/03_seasonal_trends_and_holidays.png)

### Store Performance Hierarchy & Top-vs-Worst Significance (Q1e & Q1f)
![Store Performance and Gap](reports/figures/06_store_performance_and_gap.png)

### Model Benchmark & 12-Week Multi-Store Forecast (Q2)
![Model Benchmark CV](reports/figures/07_model_benchmark_cv.png)
![12-Week Store Sales Forecast](reports/figures/08_forecast_chain_and_sample_stores.png)

<details>
<summary><strong>View All Additional Diagnostic Figures (Outliers, Unemployment, Temperature, CPI, Backtest Calibration)</strong></summary>

#### Data Quality & Festive-Peak Outliers
![Data Quality and Outliers](reports/figures/01_data_quality_and_outliers.png)

#### Unemployment Impact on Vulnerable Stores (Q1a)
![Unemployment Impact](reports/figures/02_unemployment_impact.png)

#### Temperature Confounding vs Season-Controlled Curve (Q1c)
![Temperature Effect](reports/figures/04_temperature_effect.png)

#### Heterogeneous CPI Effects Across Stores (Q1d)
![CPI Store Effects](reports/figures/05_cpi_store_effects.png)

#### Out-of-Sample Actual vs Predicted & Q4 Backtest Replay
![Out-of-Sample Backtest Validation](reports/figures/09_backtest_actual_vs_predicted.png)

</details>

---

## Interactive Dashboard & Deliverables

- **Interactive Streamlit Dashboard** ([`app/streamlit_app.py`](app/streamlit_app.py)):
  1. *Executive Overview* — Chain KPIs, actual + 12-week forecast trajectory, and 45-store growth ranking
  2. *Statistical Insights (Q1a–1f)* — Interactive Plotly drill-downs for unemployment, seasonality, temperature, CPI, and store rankings
  3. *Store Deep-Dive & 12W Forecast* — Per-store selector (`1–45`) with 80%/95% intervals, macro projections, and CSV download
  4. *Model Benchmark & Backtest* — 9-model CV leaderboard, OOF scatter, and per-store accuracy breakdown
  5. *Data Audit & Inventory Planner* — Missingness/outlier checks plus configurable safety-stock replenishment planner
- **Executed Analytical Notebook**: [`notebooks/walmart_capstone_analysis.ipynb`](notebooks/walmart_capstone_analysis.ipynb)
- **Executive Markdown Report**: [`reports/executive_summary.md`](reports/executive_summary.md)

---

## Project Structure

```text
walmart-retail-forecasting/
├── app/
│   └── streamlit_app.py                 # 5-tab interactive Plotly & Streamlit dashboard
├── data/
│   ├── raw/
│   │   ├── walmart.csv                  # Raw Walmart dataset (6,435 rows × 8 columns)
│   │   ├── Capstone-Project.pdf         # Capstone problem statement
│   │   └── reference_notebook.ipynb     # Original draft notebook archived for reference
│   └── processed/
│       └── walmart_clean.parquet        # Validated, calendar-enriched panel dataset
├── models/
│   └── walmart_forecaster_bundle.joblib # Trained forecasters & empirical conformal quantiles
├── notebooks/
│   └── walmart_capstone_analysis.ipynb  # Fully executed end-to-end Jupyter notebook
├── outputs/
│   ├── store_12_week_forecasts.csv      # 540 store-week forecasts + 80%/95% intervals
│   ├── model_benchmark_metrics.csv      # 9-model 4-fold rolling CV leaderboard
│   ├── fold_benchmark_metrics.csv       # Per-fold out-of-sample metrics
│   ├── store_forecast_accuracy.csv      # Store-level WAPE, RMSE, MAE, R²
│   ├── statistical_insights.json        # Structured findings for Q1a–1f & data audit
│   └── *.csv                            # Store rankings, unemployment, CPI, temp, seasonal summaries
├── reports/
│   ├── executive_summary.md             # Data-grounded executive summary report
│   └── figures/                         # 9 high-resolution analytical & forecast figures (PNG)
├── scripts/
│   └── build_notebook.py                # Reproducible notebook builder & executor
├── src/walmart_analytics/
│   ├── config.py                        # Paths, domain constants & holiday dates
│   ├── data.py                          # Strict DD-MM-YYYY parsing, imputation & outlier checks
│   ├── stats_analysis.py                # Fixed-effects, FDR tests, STL & Q1a–1f analysis
│   ├── eda.py                           # Publication-quality matplotlib/seaborn figures
│   ├── features.py                      # Leak-free lag/YoY features & exogenous forecasts
│   ├── forecasting.py                   # Rolling CV, model benchmarking, ensemble & intervals
│   └── reporting.py                     # Forecast diagnostics & markdown report generator
├── tests/
│   └── test_pipeline.py                 # Automated pytest suite (unit, leakage & AppTest)
├── pyproject.toml                       # Package metadata & dependencies
└── run_pipeline.py                      # One-command full pipeline runner
```

---

## Quickstart

### 1. Clone & Install Dependencies

Using **`uv`** (recommended):
```bash
git clone https://github.com/Ravish945/walmart-retail-forecasting.git
cd walmart-retail-forecasting
uv venv .venv --python python3
uv pip install --python .venv/bin/python -e ".[dev]"
```

Or using standard **`pip`**:
```bash
git clone https://github.com/Ravish945/walmart-retail-forecasting.git
cd walmart-retail-forecasting
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the Complete Pipeline
```bash
.venv/bin/python run_pipeline.py
```

### 3. Launch the Interactive Dashboard
```bash
.venv/bin/streamlit run app/streamlit_app.py
```

### 4. Verify Tests, Linting & Notebook Build
```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests scripts app run_pipeline.py
.venv/bin/python scripts/build_notebook.py
```
