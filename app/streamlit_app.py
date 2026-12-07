"""Interactive Retail Analytics & 12-Week Sales Forecasting Dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

SRC_PATH = Path(__file__).resolve().parents[1] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from walmart_analytics.config import (
    BACKTEST_METRICS_PATH,
    CLEAN_DATA_PATH,
    FORECAST_OUTPUT_PATH,
    INSIGHTS_JSON_PATH,
    OUTPUTS_DIR,
    STORE_METRICS_PATH,
)

st.set_page_config(
    page_title="Walmart Retail Intelligence & 12-Week Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
    }
    .insight-box {
        background: #EFF6FF;
        border-left: 4px solid #0071CE;
        padding: 0.9rem 1.1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_artifacts() -> dict:
    clean_df = pd.read_parquet(CLEAN_DATA_PATH)
    clean_df["Date"] = pd.to_datetime(clean_df["Date"])
    forecasts = pd.read_csv(FORECAST_OUTPUT_PATH, parse_dates=["Date"])
    benchmark = pd.read_csv(BACKTEST_METRICS_PATH)
    fold_metrics = pd.read_csv(OUTPUTS_DIR / "fold_benchmark_metrics.csv")
    store_acc = pd.read_csv(STORE_METRICS_PATH)
    oof = pd.read_csv(OUTPUTS_DIR / "oof_backtest_predictions.csv", parse_dates=["Date"])
    perf = pd.read_csv(OUTPUTS_DIR / "store_performance_rankings.csv")
    unemp = pd.read_csv(OUTPUTS_DIR / "store_unemployment_impact.csv")
    cpi = pd.read_csv(OUTPUTS_DIR / "store_cpi_impact.csv")
    temp_tbl = pd.read_csv(OUTPUTS_DIR / "store_temperature_impact.csv")
    monthly = pd.read_csv(OUTPUTS_DIR / "seasonal_monthly_summary.csv")
    holiday_tbl = pd.read_csv(OUTPUTS_DIR / "seasonal_holiday_summary.csv")
    insights = json.loads(INSIGHTS_JSON_PATH.read_text(encoding="utf-8"))

    return {
        "clean_df": clean_df,
        "forecasts": forecasts,
        "benchmark": benchmark,
        "fold_metrics": fold_metrics,
        "store_acc": store_acc,
        "oof": oof,
        "perf": perf,
        "unemp": unemp,
        "cpi": cpi,
        "temp": temp_tbl,
        "monthly": monthly,
        "holiday": holiday_tbl,
        "insights": insights,
    }


def main() -> None:
    if not FORECAST_OUTPUT_PATH.exists() or not CLEAN_DATA_PATH.exists():
        st.error("Pipeline artifacts not found. Run `.venv/bin/python run_pipeline.py` first.")
        st.stop()

    data = load_artifacts()
    clean_df = data["clean_df"]
    forecasts = data["forecasts"]
    benchmark = data["benchmark"]
    perf = data["perf"]
    insights_all = data["insights"]
    stats_sum = insights_all["statistical_insights"]
    quality = insights_all["data_quality"]

    st.title("Walmart Retail Analytics & 12-Week Demand Forecasting")
    st.caption(
        f"45 Stores · {quality['clean_rows']:,} Historical Store-Weeks "
        f"({quality['date_start']} → {quality['date_end']}) · Next 12-Week Horizon (Nov 2012 – Jan 2013)"
    )

    with st.sidebar:
        st.header("Navigation & Filters")
        selected_store = st.selectbox(
            "Focus Store ID (1–45)",
            options=sorted(clean_df["Store"].unique().tolist()),
            index=19,  # Default to Top Store #20
        )
        safety_buffer_pct = st.slider(
            "Inventory Safety Buffer (% above forecast)", min_value=0, max_value=25, value=8
        )
        st.divider()
        best_row = benchmark.iloc[0]
        st.metric("Production Model", str(best_row["Model"]))
        st.metric("4-Fold Out-of-Sample WAPE", f"{best_row['WAPE_Pct']:.2f}%")
        st.metric("Q4 Holiday Fold WAPE", f"{best_row['Q4_Holiday_Fold_WAPE_Pct']:.2f}%")
        st.metric("Out-of-Sample R²", f"{best_row['R2']:.4f}")

    tab_exec, tab_stats, tab_store, tab_models, tab_inventory = st.tabs(
        [
            "Executive Overview",
            "Statistical Insights (Q1a–1f)",
            "Store Deep-Dive & 12W Forecast",
            "Model Benchmark & Backtest",
            "Data Audit & Inventory Planner",
        ]
    )

    # TAB 1: EXECUTIVE OVERVIEW
    with tab_exec:
        total_hist_sales = float(clean_df["Weekly_Sales"].sum())
        total_fc_sales = float(forecasts["Predicted_Weekly_Sales"].sum())
        q1f = stats_sum["q1f_worst_store_and_significance"]
        q1b = stats_sum["q1b_seasonality"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Historical Chain Revenue", f"${total_hist_sales / 1e9:.2f}B", "143 weeks · 45 stores")
        c2.metric("Next 12-Week Forecast", f"${total_fc_sales / 1e6:.1f}M", "Nov 2012 – Jan 2013")
        c3.metric(
            "Top vs Worst Store Gap",
            f"Store {q1f['highest_store']} vs {q1f['worst_store']}",
            f"{q1f['performance_ratio_top_to_worst']:.2f}x volume (p={q1f['welch_p_value']:.1e})",
        )
        c4.metric(
            "Holiday Peak Season",
            f"{q1b['peak_month']} (+{q1b['peak_month_lift_pct']:.1f}%)",
            f"STL Strength: {q1b['stl_seasonal_strength']:.3f}",
        )

        hist_chain = clean_df.groupby("Date", as_index=False)["Weekly_Sales"].sum().sort_values("Date")
        fc_chain = (
            forecasts.groupby("Date", as_index=False)
            .agg(
                Predicted_Weekly_Sales=("Predicted_Weekly_Sales", "sum"),
                PI_80_Lower=("PI_80_Lower", "sum"),
                PI_80_Upper=("PI_80_Upper", "sum"),
                PI_95_Lower=("PI_95_Lower", "sum"),
                PI_95_Upper=("PI_95_Upper", "sum"),
            )
            .sort_values("Date")
        )

        fig_chain = go.Figure()
        fig_chain.add_trace(
            go.Scatter(
                x=hist_chain["Date"],
                y=hist_chain["Weekly_Sales"],
                mode="lines",
                name="Historical Actual",
                line={"color": "#003057", "width": 2.2},
            )
        )
        fig_chain.add_trace(
            go.Scatter(
                x=fc_chain["Date"],
                y=fc_chain["PI_95_Upper"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_chain.add_trace(
            go.Scatter(
                x=fc_chain["Date"],
                y=fc_chain["PI_95_Lower"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(200, 75, 49, 0.14)",
                line={"width": 0},
                name="95% Prediction Band",
            )
        )
        fig_chain.add_trace(
            go.Scatter(
                x=fc_chain["Date"],
                y=fc_chain["Predicted_Weekly_Sales"],
                mode="lines+markers",
                name="12-Week Forecast",
                line={"color": "#C84B31", "width": 2.8},
            )
        )
        fig_chain.update_layout(
            title="Chain-Wide Weekly Sales History & 12-Week Holiday Horizon Forecast",
            yaxis_title="Weekly Sales ($)",
            hovermode="x unified",
            height=430,
        )
        st.plotly_chart(fig_chain, use_container_width=True)

        fig_rank = px.bar(
            perf.sort_values("Total_Sales", ascending=False),
            x=perf.sort_values("Total_Sales", ascending=False)["Store"].astype(str),
            y="Mean_Weekly_Sales",
            color="Matched_YoY_Growth_2010_2012_Pct",
            color_continuous_scale="RdYlGn",
            title="All 45 Stores Ranked by Mean Weekly Sales (Colored by 2010→2012 Matched YoY Growth %)",
            labels={"x": "Store ID", "Mean_Weekly_Sales": "Mean Weekly Sales ($)", "Matched_YoY_Growth_2010_2012_Pct": "YoY Growth %"},
        )
        fig_rank.update_layout(height=390)
        st.plotly_chart(fig_rank, use_container_width=True)

    # TAB 2: STATISTICAL INSIGHTS (Q1a - 1f)
    with tab_stats:
        q1a = stats_sum["q1a_unemployment_impact"]
        q1c = stats_sum["q1c_temperature_effect"]
        q1d = stats_sum["q1d_cpi_effect"]
        q1f = stats_sum["q1f_worst_store_and_significance"]

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("1a. Unemployment Rate Impact")
            st.markdown(
                f"""<div class="insight-box">
                <b>Fixed-Effects Slope:</b> ${q1a['fixed_effects_slope_per_1pct']:,.0f}/week per +1pp unemployment (p = {q1a['fixed_effects_p']:.2e}).<br>
                <b>{q1a['n_stores_sig_negative_fdr']} of 45 stores</b> show significant negative impact (FDR q &lt; 0.05).
                </div>""",
                unsafe_allow_html=True,
            )
            unemp_top = data["unemp"].sort_values("Pct_Sales_Change_Per_1Pct_Unemp").head(12)
            fig_u = px.bar(
                unemp_top.sort_values("Pct_Sales_Change_Per_1Pct_Unemp", ascending=False),
                x="Pct_Sales_Change_Per_1Pct_Unemp",
                y="Store",
                orientation="h",
                color="Impact_Direction",
                color_discrete_map={"Negatively Affected": "#C84B31", "Not Significant": "#64748B", "Positively Associated": "#2A9D8F"},
                title="Most Unemployment-Sensitive Stores (% Sales Change / +1pp)",
            )
            fig_u.update_yaxes(type="category")
            st.plotly_chart(fig_u, use_container_width=True)

        with col_r:
            st.subheader("1b. Seasonal Trends & Holiday Lift")
            st.markdown(
                f"""<div class="insight-box">
                <b>STL Seasonal Strength:</b> {q1b['stl_seasonal_strength']:.4f} (Kruskal-Wallis p = {q1b['monthly_kruskal_p']:.2e}).<br>
                <b>Peak:</b> {q1b['peak_month']} (+{q1b['peak_month_lift_pct']:.1f}%) via Thanksgiving & Pre-Christmas shopping; <b>Trough:</b> {q1b['trough_month']} ({q1b['trough_month_diff_pct']:.1f}%).
                </div>""",
                unsafe_allow_html=True,
            )
            fig_m = px.bar(
                data["monthly"],
                x="Month_Name",
                y="Pct_vs_Annual_Avg",
                color="Pct_vs_Annual_Avg",
                color_continuous_scale="RdBu_r",
                title="Monthly Sales Deviation vs Annual Mean (%)",
            )
            st.plotly_chart(fig_m, use_container_width=True)

        col_l2, col_r2 = st.columns(2)
        with col_l2:
            st.subheader("1c. Temperature Effect (Confounding vs True Weather)")
            st.markdown(
                f"""<div class="insight-box">
                Raw negative correlation (r = {q1c['pooled_pearson_r']:.3f}) is driven by cold-weather Q4 holidays.
                Controlling for Month & Store drops significant stores from <b>{q1c['n_stores_sig_unadjusted_fdr']} → {q1c['n_stores_sig_season_controlled_fdr']}</b>, leaving a mild inverted-U curve peaking around ~67°F.
                </div>""",
                unsafe_allow_html=True,
            )
            fig_t = px.scatter(
                data["temp"],
                x="Mean_Temp_F",
                y="Pearson_r",
                hover_data=["Store", "OLS_Slope_Per_1F", "SeasonCtrl_FDR_q"],
                title="Per-Store Raw Temperature Correlation vs Mean Climate (°F)",
                color="SeasonCtrl_FDR_q",
                color_continuous_scale="Tealrose",
            )
            fig_t.add_hline(y=0, line_dash="dash")
            st.plotly_chart(fig_t, use_container_width=True)

        with col_r2:
            st.subheader("1d. CPI Impact Across Stores")
            st.markdown(
                f"""<div class="insight-box">
                Fixed-effects average slope: <b>+${q1d['fixed_effects_slope_per_1cpi']:,.0f}/week per +1 CPI</b> (p = {q1d['fixed_effects_p']:.2e}).
                However, <b>{q1d['n_stores_sig_positive_fdr']} stores</b> correlate positively while <b>{q1d['n_stores_sig_negative_fdr']} stores</b> correlate negatively (Store 36 r = -0.915).
                </div>""",
                unsafe_allow_html=True,
            )
            cpi_sorted = data["cpi"].sort_values("Pearson_r")
            fig_c = px.bar(
                cpi_sorted,
                x=cpi_sorted["Store"].astype(str),
                y="Pearson_r",
                color="CPI_Effect_Category",
                color_discrete_map={"Positive Association": "#2A9D8F", "Negative Association": "#C84B31", "Not Significant": "#94A3B8"},
                title="Per-Store CPI vs Weekly Sales Correlation (FDR-Adjusted)",
            )
            st.plotly_chart(fig_c, use_container_width=True)

        st.subheader("1e & 1f. Top vs Worst Performing Stores & Significance")
        st.dataframe(
            perf[
                [
                    "Rank",
                    "Store",
                    "Total_Sales",
                    "Mean_Weekly_Sales",
                    "CV_Pct",
                    "Holiday_Lift_Pct",
                    "Matched_YoY_Growth_2010_2012_Pct",
                ]
            ].style.format(
                {
                    "Total_Sales": "${:,.0f}",
                    "Mean_Weekly_Sales": "${:,.0f}",
                    "CV_Pct": "{:.2f}%",
                    "Holiday_Lift_Pct": "{:+.2f}%",
                    "Matched_YoY_Growth_2010_2012_Pct": "{:+.2f}%",
                }
            ),
            use_container_width=True,
            height=300,
        )

    # TAB 3: STORE DEEP DIVE & 12W FORECAST
    with tab_store:
        s_hist = clean_df[clean_df["Store"] == selected_store].sort_values("Date")
        s_fc = forecasts[forecasts["Store"] == selected_store].sort_values("Date")
        s_acc = data["store_acc"][data["store_acc"]["Store"] == selected_store].iloc[0]
        s_perf = perf[perf["Store"] == selected_store].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"Store {selected_store} Rank", f"#{int(s_perf['Rank'])} / 45")
        k2.metric("Historical Weekly Avg", f"${s_perf['Mean_Weekly_Sales']:,.0f}")
        k3.metric("12-Week Forecast Total", f"${s_fc['Predicted_Weekly_Sales'].sum():,.0f}")
        k4.metric("Out-of-Sample Store WAPE", f"{s_acc['WAPE_Pct']:.2f}%")

        fig_s = go.Figure()
        fig_s.add_trace(
            go.Scatter(
                x=s_hist["Date"],
                y=s_hist["Weekly_Sales"],
                mode="lines",
                name="Historical Actual",
                line={"color": "#003057", "width": 2},
            )
        )
        fig_s.add_trace(
            go.Scatter(
                x=s_fc["Date"],
                y=s_fc["PI_95_Upper"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_s.add_trace(
            go.Scatter(
                x=s_fc["Date"],
                y=s_fc["PI_95_Lower"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(0, 113, 206, 0.14)",
                line={"width": 0},
                name="95% Interval",
            )
        )
        fig_s.add_trace(
            go.Scatter(
                x=s_fc["Date"],
                y=s_fc["PI_80_Upper"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_s.add_trace(
            go.Scatter(
                x=s_fc["Date"],
                y=s_fc["PI_80_Lower"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(0, 113, 206, 0.26)",
                line={"width": 0},
                name="80% Interval",
            )
        )
        fig_s.add_trace(
            go.Scatter(
                x=s_fc["Date"],
                y=s_fc["Predicted_Weekly_Sales"],
                mode="lines+markers",
                name="Forecast",
                line={"color": "#C84B31", "width": 2.6},
            )
        )
        fig_s.update_layout(
            title=f"Store {selected_store} — Historical Sales & 12-Week Forecast with Prediction Intervals",
            yaxis_title="Weekly Sales ($)",
            hovermode="x unified",
            height=450,
        )
        st.plotly_chart(fig_s, use_container_width=True)

        st.subheader(f"Store {selected_store} — 12-Week Forecast Schedule")
        disp_fc = s_fc[
            [
                "Horizon_Week",
                "Date",
                "Holiday_Event",
                "Predicted_Weekly_Sales",
                "PI_80_Lower",
                "PI_80_Upper",
                "PI_95_Lower",
                "PI_95_Upper",
                "Temperature",
                "CPI",
                "Unemployment",
            ]
        ].copy()
        disp_fc["Date"] = disp_fc["Date"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            disp_fc.style.format(
                {
                    "Predicted_Weekly_Sales": "${:,.2f}",
                    "PI_80_Lower": "${:,.2f}",
                    "PI_80_Upper": "${:,.2f}",
                    "PI_95_Lower": "${:,.2f}",
                    "PI_95_Upper": "${:,.2f}",
                    "Temperature": "{:.1f}°F",
                    "CPI": "{:.2f}",
                    "Unemployment": "{:.2f}%",
                }
            ),
            use_container_width=True,
        )
        st.download_button(
            "Download All 45 Stores 12-Week Forecasts (CSV)",
            data=forecasts.to_csv(index=False).encode("utf-8"),
            file_name="walmart_45_stores_12_week_forecasts.csv",
            mime="text/csv",
        )

    # TAB 4: MODEL BENCHMARK & BACKTEST
    with tab_models:
        st.subheader("4-Fold Rolling-Origin Cross-Validation Leaderboard (2,160 Predictions)")
        st.dataframe(
            benchmark.style.format(
                {
                    "RMSE": "${:,.0f}",
                    "MAE": "${:,.0f}",
                    "WAPE_Pct": "{:.2f}%",
                    "MAPE_Pct": "{:.2f}%",
                    "SMAPE_Pct": "{:.2f}%",
                    "R2": "{:.4f}",
                    "Bias_Pct": "{:+.2f}%",
                    "Q4_Holiday_Fold_WAPE_Pct": "{:.2f}%",
                    "Q4_Holiday_Fold_RMSE": "${:,.0f}",
                }
            ),
            use_container_width=True,
        )

        best_col = f"pred_{benchmark.iloc[0]['Model']}"
        oof_sample = data["oof"].copy()
        fig_oof = px.scatter(
            oof_sample,
            x="Weekly_Sales",
            y=best_col,
            color="Holiday_Event",
            opacity=0.65,
            title=f"Out-of-Sample Actual vs Predicted ({benchmark.iloc[0]['Model']})",
            labels={"Weekly_Sales": "Actual Weekly Sales ($)", best_col: "Predicted Sales ($)"},
        )
        max_v = max(oof_sample["Weekly_Sales"].max(), oof_sample[best_col].max())
        fig_oof.add_shape(type="line", x0=0, y0=0, x1=max_v, y1=max_v, line={"dash": "dash", "color": "#222"})
        st.plotly_chart(fig_oof, use_container_width=True)

        st.subheader("Store-Level Forecast Accuracy (Sorted Best → Hardest)")
        st.dataframe(
            data["store_acc"].style.format(
                {"RMSE": "${:,.0f}", "MAE": "${:,.0f}", "WAPE_Pct": "{:.2f}%", "MAPE_Pct": "{:.2f}%", "R2": "{:.4f}"}
            ),
            use_container_width=True,
            height=280,
        )

    # TAB 5: DATA AUDIT & INVENTORY PLANNER
    with tab_inventory:
        c_a, c_b = st.columns(2)
        with c_a:
            st.subheader("Dataset Integrity Summary")
            st.json(
                {
                    "raw_rows": quality["raw_rows"],
                    "raw_columns": quality["raw_columns"],
                    "n_stores": quality["n_stores"],
                    "date_range": f"{quality['date_start']} to {quality['date_end']}",
                    "missing_values_before": quality["missing_counts_before"],
                    "duplicate_store_date_rows": quality["duplicate_store_date_rows"],
                    "store_level_sales_outliers": quality["store_level_sales_outliers"],
                }
            )
        with c_b:
            st.subheader(f"Inventory Replenishment Plan (+{safety_buffer_pct}% Safety Stock)")
            plan = forecasts[forecasts["Store"] == selected_store][
                ["Horizon_Week", "Date", "Holiday_Event", "Predicted_Weekly_Sales", "PI_80_Upper"]
            ].copy()
            plan["Date"] = plan["Date"].dt.strftime("%Y-%m-%d")
            plan["Recommended_Stock_Target"] = plan["Predicted_Weekly_Sales"] * (1.0 + safety_buffer_pct / 100.0)
            plan["Peak_Surge_Cover"] = plan[["Recommended_Stock_Target", "PI_80_Upper"]].max(axis=1)
            st.dataframe(
                plan.style.format(
                    {
                        "Predicted_Weekly_Sales": "${:,.0f}",
                        "PI_80_Upper": "${:,.0f}",
                        "Recommended_Stock_Target": "${:,.0f}",
                        "Peak_Surge_Cover": "${:,.0f}",
                    }
                ),
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
