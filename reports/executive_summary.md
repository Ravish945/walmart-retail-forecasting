# Walmart Retail Analytics & 12-Week Sales Forecasting — Executive Report

## 1. Data Integrity & Outlier Diagnostics
- **Dataset Scope**: 6,435 store-weeks across **45 stores** and **143 consecutive Fridays** (`2010-02-05` to `2012-10-26`).
- **Completeness & Duplicates**: **0 missing values** across all 8 raw columns (`0` rows dropped, `0` duplicate `(Store, Date)` rows). Automated missing-value imputation and chronological `DD-MM-YYYY` parsing are built into `src/walmart_analytics/data.py`.
- **Outlier Analysis**: Global IQR flags 34 high-sales weeks (0.53%) — **30 of those 34** occur on Holiday or Pre-Christmas weeks. At the store level, 193 of 300 IQR outliers occur during Q4 festive surges. Therefore, holiday demand spikes are **preserved** rather than clipped.

---

## 2. Key Statistical & Business Insights (Questions 1a–1f)

### 1a. Does Unemployment Affect Weekly Sales, and Which Stores Suffer Most?
- **Yes — statistically significant negative impact.** Pooled Pearson correlation is `r = -0.1062` (`p = 1.34e-17`), and controlling for store baseline size and month seasonality in a fixed-effects panel model reveals an average drop of **`$28,335.50` per week for every +1.0 percentage point rise in unemployment** (`p = 3.85e-34`).
- Across individual stores, **11 out of 45 stores** show statistically significant negative sales impact (Benjamini-Hochberg FDR `q < 0.05`).

| Store | Pearson r | FDR q-value | Slope ($ / +1pp Unemp) | % Sales Drop per +1pp |
|---|---:|---:|---:|---:|
| Store 38 | -0.785 | 0.00e+00 | $-27,800 | -7.21% |
| Store 44 | -0.780 | 0.00e+00 | $-20,161 | -6.66% |
| Store 39 | -0.385 | 1.90e-05 | $-119,050 | -8.21% |
| Store 42 | -0.356 | 9.40e-05 | $-21,230 | -3.82% |
| Store 41 | -0.351 | 1.13e-04 | $-166,181 | -13.10% |

### 1b. Seasonal Trends — When and Why?
- **Strong seasonal cycle (STL Seasonal Strength = `0.9918`**, monthly Kruskal-Wallis `H = 58.99`, `p = 1.42e-08`).
- **Peak Season**: **Dec (`+22.44%` vs annual average)**, driven by **ISO Week 51** (Pre-Christmas gift & pantry rush, `$78.96M` chain mean) and **ISO Week 47** (Thanksgiving / Black Friday promotions, `$66.21M` chain mean).
- **Trough Season**: **Jan (`-11.76%` vs annual average)**, reflecting post-holiday household budget reset and gift-card/returns normalization.
- **Holiday Flag Lift**: Flagged holiday weeks average `$1,122,887.89` vs `$1,041,256.38` on non-holiday weeks (`+7.84%`, Welch `t = 2.68`, `p = 0.0076`).

### 1c. Does Temperature Affect Weekly Sales?
- **Apparent negative correlation is largely holiday confounding, with a subtle nonlinear effect inside seasons.** Unadjusted pooled correlation is `r = -0.0638` (`p = 3.01e-07`), mainly because freezing temperatures coincide with November–December holidays (`18.7%` holiday share below 35°F vs `4.3%` above 75°F).
- Once store baselines, month seasonality, and festive peaks are controlled, the number of stores with significant linear temperature correlation drops from **19** to **1** (FDR `q < 0.05`), and the fixed-effects model uncovers a gentle **inverted-U quadratic relationship** (`+$3,840/°F`, quadratic `-28.49`, `p = 1.77e-08`), peaking in mild weather (~67°F) and dipping slightly in extreme weather.

### 1d. How Does CPI Affect Weekly Sales Across Stores?
- **Mixed, store-specific effects masked by Simpson's paradox.** Pooled correlation (`r = -0.0726`) appears negative only because high-CPI regions include several smaller stores. Within-store fixed-effects analysis yields an average positive nominal slope of **`+$3,263.54` per +1 CPI point** (`p = 1.33e-13`).
- At the store level (FDR `q < 0.05`), **14 stores** show positive CPI-sales co-movement (led by Stores 38, 44, 39, 41, 42), whereas **7 stores** exhibit significant negative association (led by Stores 36, 35, 14), signaling inflation-driven demand sensitivity or local share erosion.

### 1e. Top Performing Stores
- **#1 Store Overall**: **Store 20** (`$301,397,792.46` total, `$2,107,676.87`/week). Most consistent store: **Store 37** (`CV = 4.21%`).

| Rank | Store | Total Sales (143 wks) | Mean Weekly Sales | Volatility (CV) | Matched YoY Growth (2010–2012) |
|---:|---|---:|---:|---:|---:|
| #1 | Store 20 | $301,397,792.46 | $2,107,676.87 | 13.09% | +4.71% |
| #2 | Store 4 | $299,543,953.38 | $2,094,712.96 | 12.71% | +14.54% |
| #3 | Store 14 | $288,999,911.34 | $2,020,978.40 | 15.71% | -14.98% |
| #4 | Store 13 | $286,517,703.80 | $2,003,620.31 | 13.25% | +7.40% |
| #5 | Store 2 | $275,382,440.98 | $1,925,751.34 | 12.34% | +0.23% |

### 1f. Worst Performing Store & Significance of Top-vs-Worst Gap
- **Worst Performing Store**: **Store 33** (`$37,160,221.96` total, `$259,861.69`/week).
- **Performance Gap**: Store 20 generates **8.11×** the revenue of Store 33 — an extra **`$264,237,570.50`** cumulatively (`$1,847,815.18`/week; 95% CI: `[$1,802,038, $1,893,592]`).
- **Statistical Significance**: Welch's `t = 79.78` (`p = 3.52e-121`), Mann-Whitney `U = 20,449` (`p = 2.11e-48`), and **Cohen's `d = 9.44`** confirm an overwhelming, structurally distinct volume gap (chain-wide 45-store ANOVA `F = 1613.30`, `p < 1e-300`).

---

## 3. Predictive Modeling & 12-Week Sales Forecasts (Nov 2, 2012 – Jan 18, 2013)

### Rolling-Origin Backtest Benchmark (4 Folds × 12 Weeks × 45 Stores = 2,160 Predictions)
| Model | Overall WAPE | Overall MAPE | RMSE ($) | MAE ($) | R² | Q4 Holiday Fold WAPE |
|---|---:|---:|---:|---:|---:|---:|
| Weighted_Ensemble | 4.25% | 4.21% | $72,713 | $45,642 | 0.9843 | 4.98% |
| Drift_Seasonal_52w | 4.45% | 4.43% | $75,851 | $47,714 | 0.9829 | 5.19% |
| Holt_Winters_ETS | 4.47% | 4.37% | $75,033 | $48,010 | 0.9832 | 5.19% |
| XGBoost_YoY_Panel | 4.81% | 4.80% | $81,124 | $51,662 | 0.9804 | 4.98% |
| ExtraTrees_YoY_Panel | 4.84% | 4.78% | $82,114 | $51,894 | 0.9799 | 5.34% |
| HistGBR_YoY_Panel | 4.99% | 5.00% | $83,920 | $53,598 | 0.9790 | 5.62% |
| Seasonal_Naive_52w | 5.68% | 6.06% | $89,543 | $60,899 | 0.9761 | 5.65% |
| Ridge_YoY_Panel | 6.46% | 6.06% | $119,401 | $69,332 | 0.9576 | 12.20% |
| XGBoost_LogLevel | 6.69% | 5.88% | $149,937 | $71,772 | 0.9331 | 12.37% |

- **Selected Production Model**: **`Weighted_Ensemble`** (Ensemble Weights: `{'Drift_Seasonal_52w': 0.352, 'Holt_Winters_ETS': 0.3477, 'XGBoost_YoY_Panel': 0.3003}`), achieving **`4.25%` WAPE**, **`R² = 0.9843`**, and **`4.98%` WAPE** on the critical Q4 holiday backtest fold.
- **12-Week Projected Chain Total (`Nov 2, 2012 – Jan 18, 2013`)**: **`$636,538,353.98`** across all 45 stores, peaking on **`2012-12-21`** (`$77,750,134.91` chain weekly sales during Pre-Christmas Peak).

---

## 4. Inventory & Supply-Chain Recommendations
1. **Front-Load Q4 Safety Stock (`Weeks 47 & 50–51`)**: Pre-allocate +43% inventory capacity for Thanksgiving week (`2012-11-23`) and +58% for Pre-Christmas Peak (`2012-12-21`), tapering sharply in early January (`2013-01-04` onward) to avoid post-holiday markdowns.
2. **Tailor Store Tier Buffers**: Prioritize automated replenishment SLAs for Top-5 megastores (`20, 4, 14, 13, 2`), while investigating structural turnaround or SKU rationalization at bottom-tier & declining outlets (`33, 44, 5, 36`, plus declining `Store 14`).
3. **Macro Early-Warning Triggers**: Flag price-sensitive elasticity promotions in unemployment-vulnerable stores (`38, 44, 39, 41, 42`) and CPI-sensitive stores (`36, 35, 14`) whenever regional labor/inflation indicators deteriorate.
