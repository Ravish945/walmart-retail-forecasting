"""Publication-grade EDA and statistical visualization suite for Walmart Capstone."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from walmart_analytics.config import FIGURES_DIR
from walmart_analytics.stats_analysis import StatisticalInsights

WALMART_NAVY = "#003057"
WALMART_BLUE = "#0071CE"
WALMART_GOLD = "#FFC220"
ALERT_CORAL = "#C84B31"
SAGE_GREEN = "#2A9D8F"
SLATE_GRAY = "#5C6B73"


def _set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D0D7DE",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": "#EAECEF",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "sans-serif",
            "axes.titleweight": "bold",
            "axes.labelweight": "semibold",
        }
    )


def _millions_fmt(x: float, _pos: int) -> str:
    if abs(x) >= 1e9:
        return f"${x / 1e9:.1f}B"
    if abs(x) >= 1e6:
        return f"${x / 1e6:.2f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:.0f}K"
    return f"${x:.0f}"


def plot_outliers_and_distributions(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Plot Weekly Sales distribution and separate festive surges from regular outliers."""
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.05, 1.25]})

    sns.histplot(
        df["Weekly_Sales"],
        bins=50,
        kde=True,
        color=WALMART_BLUE,
        alpha=0.65,
        edgecolor="white",
        ax=axes[0],
    )
    mean_v = df["Weekly_Sales"].mean()
    med_v = df["Weekly_Sales"].median()
    axes[0].axvline(mean_v, color=ALERT_CORAL, linestyle="--", linewidth=2, label=f"Mean: ${mean_v:,.0f}")
    axes[0].axvline(med_v, color=WALMART_GOLD, linestyle="-", linewidth=2, label=f"Median: ${med_v:,.0f}")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(_millions_fmt))
    axes[0].set_title("Distribution of Weekly Store Sales (6,435 Store-Weeks)")
    axes[0].set_xlabel("Weekly Sales ($)")
    axes[0].set_ylabel("Number of Store-Weeks")
    axes[0].legend(frameon=True)

    # Panel 2: Store-level outlier breakdown by Holiday vs Regular Week
    plot_df = df.copy()
    plot_df["Regime"] = np.where(
        plot_df["Is_Festive_Peak"] == 1,
        "Thanksgiving / Pre-Christmas Peak",
        np.where(plot_df["Holiday_Flag"] == 1, "Other Holiday (Super Bowl / Labor Day / Dec 30-31)", "Regular Week"),
    )
    palette = {
        "Regular Week": "#B8C4CC",
        "Other Holiday (Super Bowl / Labor Day / Dec 30-31)": WALMART_BLUE,
        "Thanksgiving / Pre-Christmas Peak": ALERT_CORAL,
    }
    sns.scatterplot(
        data=plot_df,
        x="WeekOfYear",
        y="Weekly_Sales",
        hue="Regime",
        palette=palette,
        alpha=0.68,
        s=26,
        linewidth=0,
        ax=axes[1],
    )
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_millions_fmt))
    axes[1].set_title("Store-Level Outliers Align with Q4 Festive Peaks")
    axes[1].set_xlabel("ISO Week of Year (1 - 52)")
    axes[1].set_ylabel("Weekly Sales ($)")
    axes[1].legend(title="Week Classification", loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Walmart Data Quality & Outlier Diagnostics: Zero Missing Values; Festive Peaks Preserved",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = out_dir / "01_data_quality_and_outliers.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_unemployment_impact(
    df: pd.DataFrame, insights: StatisticalInsights, out_dir: Path = FIGURES_DIR
) -> Path:
    """Visualize Question 1a: stores suffering most from unemployment increases."""
    _set_style()
    tbl = insights.unemployment_store_table.copy()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.1, 1.0]})

    top_neg = tbl.sort_values("Pct_Sales_Change_Per_1Pct_Unemp").head(12).copy()
    top_neg["Store_Label"] = "Store " + top_neg["Store"].astype(str)
    colors = [
        ALERT_CORAL if q < 0.05 else SLATE_GRAY for q in top_neg["Pearson_FDR_q"]
    ]
    bars = axes[0].barh(
        top_neg["Store_Label"][::-1],
        top_neg["Pct_Sales_Change_Per_1Pct_Unemp"][::-1],
        color=colors[::-1],
        edgecolor="white",
    )
    axes[0].axvline(0, color="#333333", linewidth=1)
    axes[0].set_xlim(top_neg["Pct_Sales_Change_Per_1Pct_Unemp"].min() * 1.24, 0.8)
    axes[0].set_title("Top 12 Most Negatively Affected Stores (% Sales per +1pp Unemp.)")
    axes[0].set_xlabel("Estimated % Change in Weekly Sales per +1.0pp Unemployment")
    axes[0].set_ylabel("")
    for bar, q_val in zip(bars, top_neg["Pearson_FDR_q"][::-1]):
        sig = " *" if q_val < 0.05 else ""
        w = bar.get_width()
        axes[0].text(
            w - 0.2,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}%{sig}",
            va="center",
            ha="right",
            color="#222222",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel 2: Scatter of most-suffering Store # vs Unemployment
    worst_unemp_store = int(top_neg.iloc[0]["Store"])
    sub = df[df["Store"] == worst_unemp_store]
    sns.regplot(
        data=sub,
        x="Unemployment",
        y="Weekly_Sales",
        scatter_kws={"color": WALMART_BLUE, "alpha": 0.65, "s": 36},
        line_kws={"color": ALERT_CORAL, "linewidth": 2.2},
        ax=axes[1],
    )
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_millions_fmt))
    r_val = float(top_neg.iloc[0]["Pearson_r"])
    q_val = float(top_neg.iloc[0]["Pearson_FDR_q"])
    axes[1].set_title(
        f"Most Impacted Example: Store {worst_unemp_store} (r = {r_val:.3f}, FDR q = {q_val:.2e})"
    )
    axes[1].set_xlabel("Regional Unemployment Rate (%)")
    axes[1].set_ylabel("Weekly Sales ($)")

    fig.suptitle(
        "Q1a: Unemployment Impact on Weekly Sales (* FDR-adjusted q < 0.05)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = out_dir / "02_unemployment_impact.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_seasonality(
    df: pd.DataFrame, insights: StatisticalInsights, out_dir: Path = FIGURES_DIR
) -> Path:
    """Visualize Question 1b: chain weekly seasonality, monthly profile, and holiday surges."""
    _set_style()
    chain = (
        df.groupby(["Date", "Holiday_Flag", "Is_Festive_Peak"], as_index=False)["Weekly_Sales"]
        .sum()
        .sort_values("Date")
    )

    fig = plt.figure(figsize=(15.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])
    ax_ts = fig.add_subplot(gs[0, :])
    ax_mon = fig.add_subplot(gs[1, 0])
    ax_hol = fig.add_subplot(gs[1, 1])

    ax_ts.plot(chain["Date"], chain["Weekly_Sales"], color=WALMART_NAVY, linewidth=1.8, label="Chain Weekly Sales")
    festive = chain[chain["Is_Festive_Peak"] == 1]
    other_hol = chain[(chain["Holiday_Flag"] == 1) & (chain["Is_Festive_Peak"] == 0)]
    ax_ts.scatter(festive["Date"], festive["Weekly_Sales"], color=ALERT_CORAL, s=65, zorder=5, label="Thanksgiving / Pre-Christmas Peak")
    ax_ts.scatter(other_hol["Date"], other_hol["Weekly_Sales"], color=WALMART_GOLD, edgecolor=WALMART_NAVY, s=55, zorder=5, label="Super Bowl / Labor Day / Dec 30-31")
    ax_ts.yaxis.set_major_formatter(mticker.FuncFormatter(_millions_fmt))
    ax_ts.set_title("Chain-Wide Weekly Sales (45 Stores Combined): Strong Q4 Holiday Seasonality")
    ax_ts.set_xlabel("Date")
    ax_ts.set_ylabel("Total Weekly Sales ($)")
    ax_ts.legend(loc="upper left", frameon=True)

    # Monthly bar chart
    mon = insights.seasonal_monthly_table
    mon_colors = [
        ALERT_CORAL if v > 5 else (WALMART_BLUE if v > 0 else "#9AA5B1")
        for v in mon["Pct_vs_Annual_Avg"]
    ]
    ax_mon.bar(mon["Month_Name"], mon["Pct_vs_Annual_Avg"], color=mon_colors, edgecolor="white")
    ax_mon.axhline(0, color="#333333", linewidth=1)
    ax_mon.set_title("Monthly Sales Index (% Deviation from Annual Mean)")
    ax_mon.set_xlabel("Month")
    ax_mon.set_ylabel("% vs Annual Average")
    for idx, val in enumerate(mon["Pct_vs_Annual_Avg"]):
        va = "bottom" if val >= 0 else "top"
        offset = 0.6 if val >= 0 else -0.8
        ax_mon.text(idx, val + offset, f"{val:+.1f}%", ha="center", va=va, fontsize=8, fontweight="bold")

    # Holiday event uplift
    hol = insights.seasonal_holiday_table.sort_values("Lift_vs_Regular_Pct")
    hol_colors = [
        ALERT_CORAL if x > 10 else (WALMART_BLUE if x > 0 else SLATE_GRAY)
        for x in hol["Lift_vs_Regular_Pct"]
    ]
    ax_hol.barh(hol["Holiday_Event"], hol["Lift_vs_Regular_Pct"], color=hol_colors, edgecolor="white")
    ax_hol.axvline(0, color="#333333", linewidth=1)
    ax_hol.set_xlim(min(-14.0, hol["Lift_vs_Regular_Pct"].min() * 1.6), hol["Lift_vs_Regular_Pct"].max() * 1.18)
    ax_hol.set_title("Holiday Week Uplift vs Regular Weeks (%)")
    ax_hol.set_xlabel("Sales Lift vs Regular Weeks (%)")
    for idx, val in enumerate(hol["Lift_vs_Regular_Pct"]):
        ha = "left" if val >= 0 else "right"
        pad = 0.8 if val >= 0 else -0.8
        ax_hol.text(val + pad, idx, f"{val:+.1f}%", va="center", ha=ha, fontsize=8.5, fontweight="bold")

    seas_strength = insights.summary_json["q1b_seasonality"]["stl_seasonal_strength"]
    fig.suptitle(
        f"Q1b: Seasonal Dynamics & Holiday Drivers (STL Seasonal Strength = {seas_strength:.2f})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    out_path = out_dir / "03_seasonal_trends_and_holidays.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_temperature_effect(
    df: pd.DataFrame, insights: StatisticalInsights, out_dir: Path = FIGURES_DIR
) -> Path:
    """Visualize Question 1c: raw vs within-store/seasonal temperature effects."""
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.8))

    bins = insights.temperature_bin_table
    sns.barplot(
        data=bins,
        x="Temp_Regime",
        y="Mean_Weekly_Sales",
        hue="Temp_Regime",
        palette=[WALMART_NAVY, WALMART_BLUE, SAGE_GREEN, WALMART_GOLD],
        legend=False,
        ax=axes[0],
    )
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_millions_fmt))
    axes[0].set_title("Mean Weekly Sales by Temperature Regime")
    axes[0].set_xlabel("Temperature Bin (°F)")
    axes[0].set_ylabel("Mean Weekly Sales ($)")
    for idx, row in bins.iterrows():
        axes[0].text(
            idx,
            row["Mean_Weekly_Sales"] + 15000,
            f"${row['Mean_Weekly_Sales']/1e6:.2f}M\n({row['Holiday_Share_Pct']:.1f}% hol.)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[0].set_ylim(0, bins["Mean_Weekly_Sales"].max() * 1.18)

    # Panel 2: Within-store de-meaned temperature vs de-meaned sales, colored by festive vs non-festive
    dem = df.copy()
    dem["Sales_Dev_Pct"] = (
        dem["Weekly_Sales"] / dem.groupby("Store")["Weekly_Sales"].transform("mean") - 1.0
    ) * 100.0
    dem["Temp_Dev_F"] = dem["Temperature"] - dem.groupby("Store")["Temperature"].transform("mean")
    reg_only = dem[dem["Is_Festive_Peak"] == 0]
    fest_only = dem[dem["Is_Festive_Peak"] == 1]

    axes[1].scatter(
        reg_only["Temp_Dev_F"],
        reg_only["Sales_Dev_Pct"],
        color=WALMART_BLUE,
        alpha=0.18,
        s=14,
        label="Non-Festive Weeks",
    )
    axes[1].scatter(
        fest_only["Temp_Dev_F"],
        fest_only["Sales_Dev_Pct"],
        color=ALERT_CORAL,
        alpha=0.65,
        s=26,
        label="Thanksgiving / Pre-Christmas",
    )
    # Binned smooth trend for non-festive weeks
    qbins = pd.qcut(reg_only["Temp_Dev_F"], q=12, duplicates="drop")
    trend = reg_only.groupby(qbins, observed=False).agg(
        x=("Temp_Dev_F", "mean"), y=("Sales_Dev_Pct", "mean")
    )
    axes[1].plot(trend["x"], trend["y"], color=WALMART_NAVY, linewidth=2.5, marker="o", label="Regular-Week Binned Mean")
    axes[1].axhline(0, color="#444444", linestyle="--", linewidth=0.9)
    axes[1].set_title("Within-Store Temperature Anomaly vs Sales Deviation (%)")
    axes[1].set_xlabel("Temperature Deviation from Store Mean (°F)")
    axes[1].set_ylabel("Sales Deviation from Store Mean (%)")
    axes[1].legend(frameon=True, fontsize=8.5)

    t_sum = insights.summary_json["q1c_temperature_effect"]
    fig.suptitle(
        f"Q1c: Temperature Effect (Pooled r={t_sum['pooled_pearson_r']:.3f}; "
        f"Season-Controlled Slope=${t_sum['fe_season_controlled_linear_slope']:+.0f}/°F, p={t_sum['fe_season_controlled_linear_p']:.3g})",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = out_dir / "04_temperature_effect.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cpi_effect(insights: StatisticalInsights, out_dir: Path = FIGURES_DIR) -> Path:
    """Visualize Question 1d: heterogeneous CPI correlations across stores."""
    _set_style()
    cpi_df = insights.cpi_store_table.sort_values("Pearson_r").copy()
    cpi_df["Store_Str"] = cpi_df["Store"].astype(str)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    color_map = {
        "Positive Association": SAGE_GREEN,
        "Negative Association": ALERT_CORAL,
        "Not Significant": "#B8C4CC",
    }
    colors = [color_map[c] for c in cpi_df["CPI_Effect_Category"]]
    axes[0].bar(cpi_df["Store_Str"], cpi_df["Pearson_r"], color=colors, edgecolor="none")
    axes[0].axhline(0, color="#222222", linewidth=1)
    axes[0].set_title("Per-Store Pearson Correlation: CPI vs Weekly Sales (All 45 Stores)")
    axes[0].set_xlabel("Store ID (Sorted by Correlation)")
    axes[0].set_ylabel("Pearson r (CPI vs Weekly Sales)")
    axes[0].tick_params(axis="x", labelrotation=90, labelsize=7.5)

    # Legend handles
    from matplotlib.patches import Patch

    legend_handles = [Patch(facecolor=v, label=k) for k, v in color_map.items()]
    axes[0].legend(handles=legend_handles, title="FDR-Adjusted (q < 0.05)", frameon=True)

    # Panel 2: Store Mean CPI vs Store CPI Correlation
    sns.scatterplot(
        data=cpi_df,
        x="Mean_CPI",
        y="Pearson_r",
        hue="CPI_Effect_Category",
        palette=color_map,
        s=75,
        alpha=0.88,
        ax=axes[1],
    )
    axes[1].axhline(0, color="#333333", linestyle="--", linewidth=0.9)
    axes[1].set_title("Regional CPI Level vs Sales Sensitivity")
    axes[1].set_xlabel("Store Mean Regional CPI")
    axes[1].set_ylabel("Correlation with Weekly Sales (r)")
    axes[1].legend(title="Effect Category", frameon=True)

    c_sum = insights.summary_json["q1d_cpi_effect"]
    fig.suptitle(
        f"Q1d: CPI Impact Across Stores (+ Sig: {c_sum['n_stores_sig_positive_fdr']} stores, "
        f"- Sig: {c_sum['n_stores_sig_negative_fdr']} stores; Fixed-Effects Slope=${c_sum['fixed_effects_slope_per_1cpi']:+,.0f}/CPI)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = out_dir / "05_cpi_store_effects.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_store_rankings_and_gap(
    df: pd.DataFrame, insights: StatisticalInsights, out_dir: Path = FIGURES_DIR
) -> Path:
    """Visualize Questions 1e & 1f: Store rankings and Top vs Worst Store gap."""
    _set_style()
    perf = insights.store_performance_table.sort_values("Total_Sales", ascending=False).copy()
    gap = insights.summary_json["q1f_worst_store_and_significance"]
    top_s = gap["highest_store"]
    worst_s = gap["worst_store"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    colors = [
        SAGE_GREEN if r <= 5 else (ALERT_CORAL if r > len(perf) - 5 else WALMART_BLUE)
        for r in perf["Rank"]
    ]
    axes[0].bar(perf["Store"].astype(str), perf["Mean_Weekly_Sales"], color=colors, edgecolor="none")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(_millions_fmt))
    axes[0].set_title("All 45 Stores Ranked by Mean Weekly Sales (Top 5 Green, Bottom 5 Coral)")
    axes[0].set_xlabel("Store ID (Ordered High → Low)")
    axes[0].set_ylabel("Mean Weekly Sales ($)")
    axes[0].tick_params(axis="x", labelrotation=90, labelsize=7.5)

    # Panel 2: Direct comparison of Top vs Worst store distributions
    sub = df[df["Store"].isin([top_s, worst_s])].copy()
    sub["Label"] = sub["Store"].map(
        {top_s: f"Store {top_s} (Highest)", worst_s: f"Store {worst_s} (Worst)"}
    )
    sns.boxplot(
        data=sub,
        x="Label",
        y="Weekly_Sales",
        hue="Label",
        palette={f"Store {top_s} (Highest)": SAGE_GREEN, f"Store {worst_s} (Worst)": ALERT_CORAL},
        legend=False,
        width=0.45,
        ax=axes[1],
    )
    sns.stripplot(
        data=sub,
        x="Label",
        y="Weekly_Sales",
        color="#222222",
        alpha=0.25,
        size=3.5,
        ax=axes[1],
    )
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(_millions_fmt))
    axes[1].set_title("Highest vs Worst Performing Store Distribution")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Weekly Sales ($)")

    callout = (
        f"Ratio: {gap['performance_ratio_top_to_worst']:.2f}x\n"
        f"Mean Gap: ${gap['mean_weekly_gap']:,.0f}/wk\n"
        f"Welch t = {gap['welch_t_stat']:.1f} (p = {gap['welch_p_value']:.2e})\n"
        f"Cohen's d = {gap['cohens_d_effect_size']:.2f}"
    )
    axes[1].text(
        0.5,
        0.86,
        callout,
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    fig.suptitle(
        f"Q1e & Q1f: Store Performance Hierarchy (Top: Store {top_s} vs Worst: Store {worst_s})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = out_dir / "06_store_performance_and_gap.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_eda_figures(
    df: pd.DataFrame, insights: StatisticalInsights, out_dir: Path = FIGURES_DIR
) -> list[Path]:
    """Generate and save all publication-quality EDA & statistical figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_outliers_and_distributions(df, out_dir),
        plot_unemployment_impact(df, insights, out_dir),
        plot_seasonality(df, insights, out_dir),
        plot_temperature_effect(df, insights, out_dir),
        plot_cpi_effect(insights, out_dir),
        plot_store_rankings_and_gap(df, insights, out_dir),
    ]
