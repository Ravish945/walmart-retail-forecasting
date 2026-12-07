# Walmart Retail Analytics & 12-Week Multi-Store Sales Forecasting

![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Scikit-Learn & XGBoost](https://img.shields.io/badge/Forecasting-XGBoost%20%7C%20ETS%20%7C%20Ensemble-2A9D8F)
![Streamlit Dashboard](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-FF4B4B?logo=streamlit&logoColor=white)
![Tests Passing](https://img.shields.io/badge/Tests-7%2F7%20Passing-brightgreen)

An end-to-end, production-structured retail analytics, statistical hypothesis-testing, and 12-week demand forecasting suite built on **6,435 weekly store observations** across **45 Walmart stores** (`2010-02-05` to `2012-10-26`).

---

## Executive Summary & Verified Findings

| Capstone Requirement | Key Empirical Finding |
|---|---|
| **Data Audit & Outliers** | **6,435 rows × 8 columns** across **45 stores × 143 contiguous Fridays** (`2010-02-05` → `2012-10-26`). **0 missing values** and **0 duplicate `(Store, Date)` rows**. Out of 300 store-level IQR sales outliers, **193 occur during Thanksgiving & Pre-Christmas surges**, so festive peaks are preserved rather than clipped. |
| **1a. Unemployment Impact** | Statistically significant negative effect: fixed-effects slope **`-$28,336/week` per +1.0pp unemployment** ($p = 3.85\times 10^{-34}$). **11 of 45 stores** suffer significant sales declines (Benjamini-Hochberg FDR $q < 0.05$), led by **Store 38** ($r = -0.785$), **Store 44** ($r = -0.780$), **Store 39** ($r = -0.385$), **Store 42** ($r = -0.356$), and **Store 41** ($r = -0.351$, $-13.10\%$ per +1pp). |
| **1b. Seasonal Trends** | Very strong seasonal pattern (**STL seasonal strength = `0.9918`**, Kruskal-Wallis $H = 59.00, p = 1.42\times 10^{-8}$). **December peaks (`+22.44%`)** driven by **ISO Week 51** (Pre-Christmas Peak, `+58.4%`) and **ISO Week 47** (Thanksgiving/Black Friday, `+43.2%`). **January troughs (`-11.76%`)** post-holiday. |
| **1c. Temperature Effect** | Apparent negative raw correlation ($r = -0.0638$) is **confounded by cold-weather Q4 holidays** (`18.7%` holiday share below 35°F vs `4.3%` above 75°F). Controlling for Store and Month drops significant stores from **19 → 1** (FDR $q < 0.05$) and reveals a gentle **inverted-U weather curve** (`+$3,840/°F`, `-28.49/°F²`, $p = 1.77\times 10^{-8}$) peaking near ~67°F. |
| **1d. CPI Impact** | Heterogeneous regional response: within-store fixed-effects slope averages **`+$3,264/week` per +1 CPI** ($p = 1.33\times 10^{-13}$), with **14 stores** positively correlated (Stores 38, 44, 39, 41, 42) and **7 stores** negatively correlated (**Store 36** $r = -0.915$, **Store 35** $r = -0.424$, **Store 14** $r = -0.420$). |
| **1e. Top Performing Stores** | **#1 Store 20** (`$301.40M` total, `$2.11M/wk`), followed by **Store 4** (`$299.54M`), **Store 14** (`$289.00M`), **Store 13** (`$286.52M`), and **Store 2** (`$275.38M`). Most stable store: **Store 37** ($\text{CV} = 4.21\%$). |
| **1f. Worst Store & Significance** | **Worst Store: Store 33** (`$37.16M` total, `$259,862/wk`). Store 20 earns **8.11×** Store 33's revenue (`+$1,847,815/wk` gap, 95% CI `[$1.80M, $1.89M]`; **Welch $t = 79.79$, $p = 3.52\times 10^{-121}$**; Mann-Whitney $p = 2.11\times 10^{-48}$; **Cohen's $d = 9.44$**; 45-store ANOVA $F = 1,613.30$). |
| **2. 12-Week Forecasting** | **`Weighted_Ensemble`** (`Drift_Seasonal_52w` + `Holt_Winters_ETS` + `XGBoost_YoY_Panel`) achieves **`4.25%` WAPE ($R^2 = 0.9843$)** across 4 rolling-origin CV folds (2,160 predictions) and **`4.98%` WAPE** on the Q4 Holiday Mirror Fold. Projected 12-week chain sales (`Nov 2, 2012 – Jan 18, 2013`): **`$636.54M`**. |

---

## Visual Highlights

### Seasonal Dynamics & Holiday Surge Drivers
![Seasonal Trends and Holidays](reports/figures/03_seasonal_trends_and_holidays.png)

### Store Performance Hierarchy & Top-vs-Worst Significance
![Store Performance and Gap](reports/figures/06_store_performance_and_gap.png)

### 4-Fold Rolling-Origin Model Benchmark & 12-Week Store Forecasts
![Model Benchmark CV](reports/figures/07_model_benchmark_cv.png)
![12-Week Store Sales Forecast](reports/figures/08_forecast_chain_and_sample_stores.png)

---

## 12-Week Forecasting Benchmark (4 Rolling Origins × 45 Stores = 2,160 OOF Predictions)

| Model | Overall WAPE | Overall MAPE | RMSE ($) | MAE ($) | $R^2$ | Q4 Holiday Fold WAPE |
|---|---:|---:|---:|---:|---:|---:|
| **`Weighted_Ensemble`** | **4.25%** | **4.21%** | **\$72,713** | **\$45,642** | **0.9843** | **4.98%** |
| `Drift_Seasonal_52w` | 4.45% | 4.43% | \$75,851 | \$47,714 | 0.9829 | 5.19% |
| `Holt_Winters_ETS` | 4.47% | 4.37% | \$75,033 | \$48,010 | 0.9832 | 5.19% |
| `XGBoost_YoY_Panel` | 4.81% | 4.80% | \$81,124 | \$51,662 | 0.9804 | 4.98% |
| `ExtraTrees_YoY_Panel` | 4.84% | 4.78% | \$82,114 | \$51,894 | 0.9799 | 5.34% |
| `HistGBR_YoY_Panel` | 4.99% | 5.00% | \$83,920 | \$53,598 | 0.9790 | 5.62% |
| `Seasonal_Naive_52w` | 5.68% | 6.06% | \$89,543 | \$60,899 | 0.9761 | 5.65% |
| `Ridge_YoY_Panel` | 6.46% | 6.06% | \$119,401 | \$69,332 | 0.9576 | 12.20% |
| `XGBoost_LogLevel` | 6.69% | 5.88% | \$149,937 | \$71,772 | 0.9331 | 12.37% |

---

## Project Structure

```text
walmart12/
├── app/
│   └── streamlit_app.py                 # 5-tab interactive Plotly & Streamlit dashboard
├── data/
│   ├── raw/
│   │   ├── walmart.csv                  # Raw Walmart dataset (6,435 rows × 8 columns)
│   │   ├── Capstone-Project.pdf         # Capstone problem statement
│   │   └── reference_notebook.ipynb     # Original draft notebook archived for reference
│   └── processed/
│       └── walmart_clean.parquet        # Cleaned, validated, calendar-enriched dataset
├── models/
│   └── walmart_forecaster_bundle.joblib # Serialized production forecasters & conformal intervals
├── notebooks/
│   └── walmart_capstone_analysis.ipynb  # Fully executed end-to-end Jupyter notebook
├── outputs/
│   ├── store_12_week_forecasts.csv      # 540 store-week forecasts + 80%/95% prediction intervals
│   ├── model_benchmark_metrics.csv      # 9-model 4-fold rolling-origin CV leaderboard
│   ├── fold_benchmark_metrics.csv       # Per-fold out-of-sample metrics
│   ├── store_forecast_accuracy.csv      # Store-by-store forecast WAPE/RMSE/R²
│   ├── statistical_insights.json        # Structured findings for Questions 1a–1f & data audit
│   └── *.csv                            # Store rankings, unemployment, CPI, temperature, seasonal tables
├── reports/
│   ├── executive_summary.md             # Full data-grounded executive report
│   └── figures/                         # 9 publication-quality analytical & forecast figures (PNG)
├── scripts/
│   └── build_notebook.py                # Reproducible Jupyter notebook generator & executor
├── src/walmart_analytics/
│   ├── config.py                        # Paths, domain constants & holiday dates
│   ├── data.py                          # Strict DD-MM-YYYY parsing, imputation & outlier analysis
│   ├── stats_analysis.py                # Panel fixed-effects, FDR tests, STL & Q1a–Q1f analytics
│   ├── eda.py                           # Matplotlib/Seaborn visualization suite
│   ├── features.py                      # Leak-free lag/YoY features & exogenous projections
│   ├── forecasting.py                   # Rolling-origin CV, model benchmark, ensemble & intervals
│   └── reporting.py                     # Forecast diagnostics & markdown report generation
├── tests/
│   └── test_pipeline.py                 # Automated pytest suite (7 unit, leakage & AppTest checks)
├── pyproject.toml                       # Dependencies & package configuration
└── run_pipeline.py                      # One-command full pipeline runner
```

---

## Quickstart

### 1. Create Environment & Install Dependencies
```bash
uv venv .venv --python /usr/bin/python3
uv pip install --python .venv/bin/python -e ".[dev]"
```

### 2. Run the Full Analytics & 12-Week Forecasting Pipeline
```bash
.venv/bin/python run_pipeline.py
```

### 3. Launch the Interactive Streamlit Dashboard
```bash
.venv/bin/streamlit run app/streamlit_app.py
```

### 4. Run Tests, Linting & Notebook Execution
```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests scripts app run_pipeline.py
.venv/bin/python scripts/build_notebook.py
```
