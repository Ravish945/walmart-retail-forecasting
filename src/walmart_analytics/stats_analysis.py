"""Statistical hypothesis testing and business insight extraction (Questions 1a-1f)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.seasonal import STL


@dataclass
class StatisticalInsights:
    """Container holding structured statistical outputs and per-store tables."""

    summary_json: dict[str, Any]
    unemployment_store_table: pd.DataFrame
    seasonal_monthly_table: pd.DataFrame
    seasonal_holiday_table: pd.DataFrame
    temperature_bin_table: pd.DataFrame
    temperature_store_table: pd.DataFrame
    cpi_store_table: pd.DataFrame
    store_performance_table: pd.DataFrame


def _safe_pearsonr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0, 1.0
    r, p = stats.pearsonr(x, y)
    return float(r), float(p)


def _safe_spearmanr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0, 1.0
    rho, p = stats.spearmanr(x, y)
    return float(rho), float(p)


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled_sd = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / pooled_sd) if pooled_sd > 0 else 0.0


def analyze_unemployment_impact(df: pd.DataFrame, alpha: float = 0.05) -> tuple[dict[str, Any], pd.DataFrame]:
    """1a. Assess whether unemployment affects weekly sales and which stores suffer most."""
    pooled_r, pooled_p = _safe_pearsonr(df["Unemployment"].to_numpy(), df["Weekly_Sales"].to_numpy())
    pooled_rho, pooled_sp_p = _safe_spearmanr(df["Unemployment"].to_numpy(), df["Weekly_Sales"].to_numpy())

    # Panel fixed-effects controlling for store baseline size and month seasonality
    fe_model = ols(
        "Weekly_Sales ~ Unemployment + Is_Festive_Peak + C(Store) + C(Month)",
        data=df,
    ).fit(cov_type="HC3")
    fe_coef = float(fe_model.params["Unemployment"])
    fe_pval = float(fe_model.pvalues["Unemployment"])

    rows = []
    for store_id, grp in df.groupby("Store"):
        x = grp["Unemployment"].to_numpy()
        y = grp["Weekly_Sales"].to_numpy()
        r, p = _safe_pearsonr(x, y)
        rho, sp_p = _safe_spearmanr(x, y)
        slope, _intercept, r_val, _p_val, _std_err = stats.linregress(x, y)

        # Seasonally-controlled store regression
        ctrl = ols("Weekly_Sales ~ Unemployment + Is_Festive_Peak + C(Month)", data=grp).fit()
        ctrl_slope = float(ctrl.params["Unemployment"])
        ctrl_p = float(ctrl.pvalues["Unemployment"])

        mean_sales = float(y.mean())
        rows.append(
            {
                "Store": int(store_id),
                "Mean_Weekly_Sales": mean_sales,
                "Mean_Unemployment": float(x.mean()),
                "Unemployment_Range": float(x.max() - x.min()),
                "Pearson_r": r,
                "Pearson_p": p,
                "Spearman_rho": rho,
                "Spearman_p": sp_p,
                "OLS_Slope_Per_1Pct": float(slope),
                "Pct_Sales_Change_Per_1Pct_Unemp": float(slope / mean_sales * 100.0),
                "SeasonCtrl_Slope_Per_1Pct": ctrl_slope,
                "SeasonCtrl_p": ctrl_p,
                "R2": float(r_val**2),
            }
        )

    store_df = pd.DataFrame(rows)
    _, q_vals, _, _ = multipletests(store_df["Pearson_p"], method="fdr_bh")
    store_df["Pearson_FDR_q"] = q_vals
    _, ctrl_q_vals, _, _ = multipletests(store_df["SeasonCtrl_p"], method="fdr_bh")
    store_df["SeasonCtrl_FDR_q"] = ctrl_q_vals

    store_df["Impact_Direction"] = np.where(
        (store_df["Pearson_FDR_q"] < alpha) & (store_df["Pearson_r"] < 0),
        "Negatively Affected",
        np.where(
            (store_df["Pearson_FDR_q"] < alpha) & (store_df["Pearson_r"] > 0),
            "Positively Associated",
            "Not Significant",
        ),
    )
    # Sort by most severe negative percentage sales drop & negative correlation
    suffering = store_df[store_df["Pearson_r"] < 0].sort_values(
        ["Pearson_FDR_q", "Pct_Sales_Change_Per_1Pct_Unemp"]
    )
    top_suffering = suffering.head(10).to_dict(orient="records")

    summary = {
        "pooled_pearson_r": round(pooled_r, 4),
        "pooled_pearson_p": pooled_p,
        "pooled_spearman_rho": round(pooled_rho, 4),
        "pooled_spearman_p": pooled_sp_p,
        "fixed_effects_slope_per_1pct": round(fe_coef, 2),
        "fixed_effects_p": fe_pval,
        "n_stores_total": len(store_df),
        "n_stores_sig_negative_fdr": int((store_df["Impact_Direction"] == "Negatively Affected").sum()),
        "n_stores_sig_positive_fdr": int((store_df["Impact_Direction"] == "Positively Associated").sum()),
        "most_suffering_stores_top5": [
            {
                "Store": int(r["Store"]),
                "Pearson_r": round(r["Pearson_r"], 4),
                "FDR_q": round(r["Pearson_FDR_q"], 6),
                "Slope_Dollar_Per_1Pct": round(r["OLS_Slope_Per_1Pct"], 2),
                "Pct_Sales_Drop_Per_1Pct": round(r["Pct_Sales_Change_Per_1Pct_Unemp"], 2),
            }
            for r in top_suffering[:5]
        ],
    }
    return summary, store_df.sort_values("Pct_Sales_Change_Per_1Pct_Unemp").reset_index(drop=True)


def analyze_seasonality(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """1b. Evaluate seasonal patterns, STL decomposition, and holiday event lifts."""
    chain_weekly = (
        df.groupby(["Date", "Holiday_Flag", "Holiday_Event", "Year", "Month", "Month_Name", "WeekOfYear"], as_index=False)[
            "Weekly_Sales"
        ]
        .sum()
        .sort_values("Date")
        .reset_index(drop=True)
    )

    stl = STL(chain_weekly.set_index("Date")["Weekly_Sales"], period=52, robust=True).fit()
    resid_var = float(np.var(stl.resid))
    seas_resid_var = float(np.var(stl.seasonal + stl.resid))
    seasonal_strength = max(0.0, 1.0 - resid_var / seas_resid_var) if seas_resid_var > 0 else 0.0

    # Monthly profile (averaged across all store-weeks in each month)
    overall_mean = float(df["Weekly_Sales"].mean())
    monthly = (
        df.groupby(["Month", "Month_Name"], as_index=False)
        .agg(
            Mean_Weekly_Sales=("Weekly_Sales", "mean"),
            Median_Weekly_Sales=("Weekly_Sales", "median"),
            Total_Sales=("Weekly_Sales", "sum"),
            N_Store_Weeks=("Weekly_Sales", "count"),
        )
        .sort_values("Month")
    )
    monthly["Pct_vs_Annual_Avg"] = (monthly["Mean_Weekly_Sales"] / overall_mean - 1.0) * 100.0

    # Monthly ANOVA / Kruskal-Wallis test on chain weekly sales
    month_groups = [grp["Weekly_Sales"].to_numpy() for _, grp in chain_weekly.groupby("Month")]
    kw_stat, kw_p = stats.kruskal(*month_groups)
    f_stat, f_p = stats.f_oneway(*month_groups)

    # Holiday Flag comparison
    hol = df.loc[df["Holiday_Flag"] == 1, "Weekly_Sales"].to_numpy()
    non_hol = df.loc[df["Holiday_Flag"] == 0, "Weekly_Sales"].to_numpy()
    t_hol, p_hol = stats.ttest_ind(hol, non_hol, equal_var=False)
    _u_hol, pu_hol = stats.mannwhitneyu(hol, non_hol, alternative="two-sided")

    holiday_table = (
        df.groupby("Holiday_Event", as_index=False)
        .agg(
            Mean_Weekly_Sales=("Weekly_Sales", "mean"),
            Median_Weekly_Sales=("Weekly_Sales", "median"),
            Total_Sales=("Weekly_Sales", "sum"),
            N_Store_Weeks=("Weekly_Sales", "count"),
        )
        .sort_values("Mean_Weekly_Sales", ascending=False)
        .reset_index(drop=True)
    )
    reg_mean = float(
        holiday_table.loc[holiday_table["Holiday_Event"] == "Regular", "Mean_Weekly_Sales"].iloc[0]
    )
    holiday_table["Lift_vs_Regular_Pct"] = (holiday_table["Mean_Weekly_Sales"] / reg_mean - 1.0) * 100.0

    # Peak ISO weeks across chain
    week_profile = (
        chain_weekly.groupby("WeekOfYear", as_index=False)["Weekly_Sales"]
        .mean()
        .sort_values("Weekly_Sales", ascending=False)
    )

    summary = {
        "stl_seasonal_strength": round(seasonal_strength, 4),
        "monthly_kruskal_H": round(float(kw_stat), 3),
        "monthly_kruskal_p": float(kw_p),
        "monthly_anova_F": round(float(f_stat), 3),
        "monthly_anova_p": float(f_p),
        "peak_month": str(monthly.loc[monthly["Mean_Weekly_Sales"].idxmax(), "Month_Name"]),
        "peak_month_lift_pct": round(float(monthly["Pct_vs_Annual_Avg"].max()), 2),
        "trough_month": str(monthly.loc[monthly["Mean_Weekly_Sales"].idxmin(), "Month_Name"]),
        "trough_month_diff_pct": round(float(monthly["Pct_vs_Annual_Avg"].min()), 2),
        "holiday_flag_mean_sales": round(float(hol.mean()), 2),
        "non_holiday_mean_sales": round(float(non_hol.mean()), 2),
        "holiday_flag_lift_pct": round(float((hol.mean() / non_hol.mean() - 1.0) * 100.0), 2),
        "holiday_welch_t": round(float(t_hol), 3),
        "holiday_welch_p": float(p_hol),
        "holiday_mannwhitney_p": float(pu_hol),
        "top_3_iso_weeks": [
            {"WeekOfYear": int(r["WeekOfYear"]), "Chain_Mean_Sales": round(float(r["Weekly_Sales"]), 2)}
            for _, r in week_profile.head(3).iterrows()
        ],
        "bottom_3_iso_weeks": [
            {"WeekOfYear": int(r["WeekOfYear"]), "Chain_Mean_Sales": round(float(r["Weekly_Sales"]), 2)}
            for _, r in week_profile.tail(3).iterrows()
        ],
    }
    return summary, monthly.reset_index(drop=True), holiday_table


def analyze_temperature_effect(df: pd.DataFrame, alpha: float = 0.05) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """1c. Evaluate temperature's linear, nonlinear, and season-controlled effect on sales."""
    temp = df["Temperature"].to_numpy()
    sales = df["Weekly_Sales"].to_numpy()
    pooled_r, pooled_p = _safe_pearsonr(temp, sales)
    pooled_rho, pooled_sp_p = _safe_spearmanr(temp, sales)

    # Fixed-effects linear & quadratic models (both raw and month-controlled)
    fe_linear = ols("Weekly_Sales ~ Temperature + C(Store)", data=df).fit(cov_type="HC3")
    fe_season = ols(
        "Weekly_Sales ~ Temperature + I(Temperature**2) + Is_Festive_Peak + C(Store) + C(Month)",
        data=df,
    ).fit(cov_type="HC3")

    # Temperature regime bins
    binned = df.copy()
    binned["Temp_Regime"] = pd.cut(
        binned["Temperature"],
        bins=[-50.0, 35.0, 55.0, 75.0, 150.0],
        labels=["Freezing (<35F)", "Cool (35-55F)", "Mild (55-75F)", "Hot (>75F)"],
    )
    bin_table = (
        binned.groupby("Temp_Regime", observed=False, as_index=False)
        .agg(
            Mean_Weekly_Sales=("Weekly_Sales", "mean"),
            Median_Weekly_Sales=("Weekly_Sales", "median"),
            N_Store_Weeks=("Weekly_Sales", "count"),
            Holiday_Share_Pct=("Holiday_Flag", lambda s: float(s.mean() * 100.0)),
        )
    )

    store_rows = []
    for store_id, grp in df.groupby("Store"):
        r, p = _safe_pearsonr(grp["Temperature"].to_numpy(), grp["Weekly_Sales"].to_numpy())
        slope, _, _, _, _ = stats.linregress(grp["Temperature"], grp["Weekly_Sales"])
        ctrl = ols("Weekly_Sales ~ Temperature + Is_Festive_Peak + C(Month)", data=grp).fit()
        store_rows.append(
            {
                "Store": int(store_id),
                "Mean_Temp_F": float(grp["Temperature"].mean()),
                "Pearson_r": r,
                "Pearson_p": p,
                "OLS_Slope_Per_1F": float(slope),
                "SeasonCtrl_Slope_Per_1F": float(ctrl.params["Temperature"]),
                "SeasonCtrl_p": float(ctrl.pvalues["Temperature"]),
            }
        )
    store_df = pd.DataFrame(store_rows)
    _, q_vals, _, _ = multipletests(store_df["Pearson_p"], method="fdr_bh")
    store_df["Pearson_FDR_q"] = q_vals
    _, ctrl_q, _, _ = multipletests(store_df["SeasonCtrl_p"], method="fdr_bh")
    store_df["SeasonCtrl_FDR_q"] = ctrl_q

    summary = {
        "pooled_pearson_r": round(pooled_r, 4),
        "pooled_pearson_p": pooled_p,
        "pooled_spearman_rho": round(pooled_rho, 4),
        "pooled_spearman_p": pooled_sp_p,
        "fe_unadjusted_slope_per_1F": round(float(fe_linear.params["Temperature"]), 2),
        "fe_unadjusted_p": float(fe_linear.pvalues["Temperature"]),
        "fe_season_controlled_linear_slope": round(float(fe_season.params["Temperature"]), 2),
        "fe_season_controlled_linear_p": float(fe_season.pvalues["Temperature"]),
        "fe_season_controlled_quad_coef": round(float(fe_season.params["I(Temperature ** 2)"]), 4),
        "fe_season_controlled_quad_p": float(fe_season.pvalues["I(Temperature ** 2)"]),
        "n_stores_sig_unadjusted_fdr": int((store_df["Pearson_FDR_q"] < alpha).sum()),
        "n_stores_sig_season_controlled_fdr": int((store_df["SeasonCtrl_FDR_q"] < alpha).sum()),
    }
    return summary, bin_table, store_df.sort_values("Pearson_r").reset_index(drop=True)


def analyze_cpi_effect(df: pd.DataFrame, alpha: float = 0.05) -> tuple[dict[str, Any], pd.DataFrame]:
    """1d. Evaluate how CPI affects weekly sales across individual stores."""
    pooled_r, pooled_p = _safe_pearsonr(df["CPI"].to_numpy(), df["Weekly_Sales"].to_numpy())
    pooled_rho, pooled_sp_p = _safe_spearmanr(df["CPI"].to_numpy(), df["Weekly_Sales"].to_numpy())

    fe_model = ols("Weekly_Sales ~ CPI + Is_Festive_Peak + C(Store) + C(Month)", data=df).fit(
        cov_type="HC3"
    )

    rows = []
    for store_id, grp in df.groupby("Store"):
        x = grp["CPI"].to_numpy()
        y = grp["Weekly_Sales"].to_numpy()
        r, p = _safe_pearsonr(x, y)
        slope, _, r_val, _, _ = stats.linregress(x, y)
        ctrl = ols("Weekly_Sales ~ CPI + Is_Festive_Peak + C(Month)", data=grp).fit()
        mean_sales = float(y.mean())
        rows.append(
            {
                "Store": int(store_id),
                "Mean_CPI": float(x.mean()),
                "CPI_Change_Span": float(x.max() - x.min()),
                "Mean_Weekly_Sales": mean_sales,
                "Pearson_r": r,
                "Pearson_p": p,
                "OLS_Slope_Per_1CPI": float(slope),
                "Pct_Sales_Change_Per_1CPI": float(slope / mean_sales * 100.0),
                "SeasonCtrl_Slope_Per_1CPI": float(ctrl.params["CPI"]),
                "SeasonCtrl_p": float(ctrl.pvalues["CPI"]),
                "R2": float(r_val**2),
            }
        )

    store_df = pd.DataFrame(rows)
    _, q_vals, _, _ = multipletests(store_df["Pearson_p"], method="fdr_bh")
    store_df["Pearson_FDR_q"] = q_vals
    _, ctrl_q, _, _ = multipletests(store_df["SeasonCtrl_p"], method="fdr_bh")
    store_df["SeasonCtrl_FDR_q"] = ctrl_q

    store_df["CPI_Effect_Category"] = np.where(
        (store_df["Pearson_FDR_q"] < alpha) & (store_df["Pearson_r"] > 0),
        "Positive Association",
        np.where(
            (store_df["Pearson_FDR_q"] < alpha) & (store_df["Pearson_r"] < 0),
            "Negative Association",
            "Not Significant",
        ),
    )

    summary = {
        "pooled_pearson_r": round(pooled_r, 4),
        "pooled_pearson_p": pooled_p,
        "pooled_spearman_rho": round(pooled_rho, 4),
        "pooled_spearman_p": pooled_sp_p,
        "fixed_effects_slope_per_1cpi": round(float(fe_model.params["CPI"]), 2),
        "fixed_effects_p": float(fe_model.pvalues["CPI"]),
        "n_stores_sig_positive_fdr": int((store_df["CPI_Effect_Category"] == "Positive Association").sum()),
        "n_stores_sig_negative_fdr": int((store_df["CPI_Effect_Category"] == "Negative Association").sum()),
        "top_positive_stores": store_df.sort_values("Pearson_r", ascending=False)
        .head(5)[["Store", "Mean_CPI", "Pearson_r", "Pearson_FDR_q", "OLS_Slope_Per_1CPI"]]
        .to_dict(orient="records"),
        "top_negative_stores": store_df.sort_values("Pearson_r", ascending=True)
        .head(5)[["Store", "Mean_CPI", "Pearson_r", "Pearson_FDR_q", "OLS_Slope_Per_1CPI"]]
        .to_dict(orient="records"),
    }
    return summary, store_df.sort_values("Pearson_r", ascending=False).reset_index(drop=True)


def analyze_store_rankings_and_gap(df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    """1e & 1f. Rank all 45 stores and test statistical significance between top and worst."""
    perf = (
        df.groupby("Store", as_index=False)
        .agg(
            Total_Sales=("Weekly_Sales", "sum"),
            Mean_Weekly_Sales=("Weekly_Sales", "mean"),
            Median_Weekly_Sales=("Weekly_Sales", "median"),
            Std_Weekly_Sales=("Weekly_Sales", "std"),
            Min_Weekly_Sales=("Weekly_Sales", "min"),
            Max_Weekly_Sales=("Weekly_Sales", "max"),
            Mean_CPI=("CPI", "mean"),
            Mean_Unemployment=("Unemployment", "mean"),
            Mean_Temperature=("Temperature", "mean"),
        )
        .sort_values("Total_Sales", ascending=False)
        .reset_index(drop=True)
    )
    perf["Rank"] = np.arange(1, len(perf) + 1)
    perf["CV_Pct"] = perf["Std_Weekly_Sales"] / perf["Mean_Weekly_Sales"] * 100.0
    perf["Share_of_Chain_Sales_Pct"] = perf["Total_Sales"] / perf["Total_Sales"].sum() * 100.0

    # Matched-window YoY growth (Weeks 6..43 exist in all 3 years 2010, 2011, 2012)
    matched = df[df["WeekOfYear"].between(6, 43)]
    yoy = matched.pivot_table(index="Store", columns="Year", values="Weekly_Sales", aggfunc="mean")
    if {2010, 2012}.issubset(yoy.columns):
        yoy_growth = ((yoy[2012] / yoy[2010]) - 1.0) * 100.0
        perf["Matched_YoY_Growth_2010_2012_Pct"] = perf["Store"].map(yoy_growth)
    else:
        perf["Matched_YoY_Growth_2010_2012_Pct"] = np.nan

    # Holiday lift per store
    hol_lift = df.pivot_table(index="Store", columns="Holiday_Flag", values="Weekly_Sales", aggfunc="mean")
    perf["Holiday_Lift_Pct"] = perf["Store"].map(((hol_lift[1] / hol_lift[0]) - 1.0) * 100.0)

    top_row = perf.iloc[0]
    bottom_row = perf.iloc[-1]
    top_store = int(top_row["Store"])
    worst_store = int(bottom_row["Store"])

    top_vals = df.loc[df["Store"] == top_store, "Weekly_Sales"].to_numpy()
    worst_vals = df.loc[df["Store"] == worst_store, "Weekly_Sales"].to_numpy()

    welch_t, welch_p = stats.ttest_ind(top_vals, worst_vals, equal_var=False)
    mw_u, mw_p = stats.mannwhitneyu(top_vals, worst_vals, alternative="two-sided")
    d_eff = _cohens_d(top_vals, worst_vals)

    # 95% CI for difference in mean weekly sales (Welch-Satterthwaite)
    diff_mean = float(top_vals.mean() - worst_vals.mean())
    se_diff = float(np.sqrt(np.var(top_vals, ddof=1) / len(top_vals) + np.var(worst_vals, ddof=1) / len(worst_vals)))
    v1 = np.var(top_vals, ddof=1) / len(top_vals)
    v2 = np.var(worst_vals, ddof=1) / len(worst_vals)
    df_welch = (v1 + v2) ** 2 / ((v1**2) / (len(top_vals) - 1) + (v2**2) / (len(worst_vals) - 1))
    t_crit = float(stats.t.ppf(0.975, df=df_welch))
    ci_low, ci_high = diff_mean - t_crit * se_diff, diff_mean + t_crit * se_diff

    # Chain-wide one-way ANOVA across all 45 stores
    all_groups = [grp["Weekly_Sales"].to_numpy() for _, grp in df.groupby("Store")]
    anova_f, anova_p = stats.f_oneway(*all_groups)

    top_summary = {
        "top_store": top_store,
        "top_5_stores": perf.head(5)[
            ["Rank", "Store", "Total_Sales", "Mean_Weekly_Sales", "CV_Pct", "Matched_YoY_Growth_2010_2012_Pct"]
        ].to_dict(orient="records"),
        "most_consistent_store": int(perf.loc[perf["CV_Pct"].idxmin(), "Store"]),
        "lowest_cv_pct": round(float(perf["CV_Pct"].min()), 2),
    }

    gap_summary = {
        "highest_store": top_store,
        "highest_total_sales": round(float(top_row["Total_Sales"]), 2),
        "highest_mean_weekly_sales": round(float(top_row["Mean_Weekly_Sales"]), 2),
        "worst_store": worst_store,
        "worst_total_sales": round(float(bottom_row["Total_Sales"]), 2),
        "worst_mean_weekly_sales": round(float(bottom_row["Mean_Weekly_Sales"]), 2),
        "bottom_5_stores": perf.tail(5)[
            ["Rank", "Store", "Total_Sales", "Mean_Weekly_Sales", "CV_Pct", "Matched_YoY_Growth_2010_2012_Pct"]
        ].to_dict(orient="records"),
        "total_sales_gap": round(float(top_row["Total_Sales"] - bottom_row["Total_Sales"]), 2),
        "mean_weekly_gap": round(diff_mean, 2),
        "mean_weekly_gap_95ci": [round(ci_low, 2), round(ci_high, 2)],
        "performance_ratio_top_to_worst": round(float(top_row["Total_Sales"] / bottom_row["Total_Sales"]), 2),
        "welch_t_stat": round(float(welch_t), 3),
        "welch_p_value": float(welch_p),
        "mannwhitney_u_stat": float(mw_u),
        "mannwhitney_p_value": float(mw_p),
        "cohens_d_effect_size": round(d_eff, 3),
        "all_45_stores_anova_F": round(float(anova_f), 3),
        "all_45_stores_anova_p": float(anova_p),
    }
    return top_summary, gap_summary, perf


def run_statistical_analysis(df: pd.DataFrame, alpha: float = 0.05) -> StatisticalInsights:
    """Execute complete statistical analysis answering Capstone Questions 1a-1f."""
    unemp_summary, unemp_table = analyze_unemployment_impact(df, alpha=alpha)
    seas_summary, monthly_table, holiday_table = analyze_seasonality(df)
    temp_summary, temp_bins, temp_stores = analyze_temperature_effect(df, alpha=alpha)
    cpi_summary, cpi_table = analyze_cpi_effect(df, alpha=alpha)
    top_summary, gap_summary, perf_table = analyze_store_rankings_and_gap(df)

    summary_json = {
        "q1a_unemployment_impact": unemp_summary,
        "q1b_seasonality": seas_summary,
        "q1c_temperature_effect": temp_summary,
        "q1d_cpi_effect": cpi_summary,
        "q1e_top_performing_stores": top_summary,
        "q1f_worst_store_and_significance": gap_summary,
    }
    return StatisticalInsights(
        summary_json=summary_json,
        unemployment_store_table=unemp_table,
        seasonal_monthly_table=monthly_table,
        seasonal_holiday_table=holiday_table,
        temperature_bin_table=temp_bins,
        temperature_store_table=temp_stores,
        cpi_store_table=cpi_table,
        store_performance_table=perf_table,
    )
