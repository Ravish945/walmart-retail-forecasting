"""Leak-free time-series feature engineering and exogenous horizon projection."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from walmart_analytics.config import HOLIDAY_EVENT_DATES
from walmart_analytics.data import label_holiday_event

FEATURE_COLUMNS_MODEL = [
    "Store",
    "Holiday_Flag",
    "Is_SuperBowl",
    "Is_LaborDay",
    "Is_Thanksgiving",
    "Is_PreChristmas",
    "Is_ChristmasWeek",
    "Is_PostHoliday_Jan",
    "Days_To_Thanksgiving",
    "Days_To_Christmas",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
    "sin_w1",
    "cos_w1",
    "sin_w2",
    "cos_w2",
    "sin_w3",
    "cos_w3",
    "sin_w4",
    "cos_w4",
    "sin_w5",
    "cos_w5",
    "sin_w6",
    "cos_w6",
    "log_lag_1",
    "log_lag_2",
    "log_lag_3",
    "log_lag_4",
    "log_lag_8",
    "log_lag_13",
    "log_lag_26",
    "log_lag_52",
    "log_roll_mean_4",
    "log_roll_mean_12",
    "log_roll_mean_26",
    "roll_std_12_rel",
    "log_yoy_ratio_12w",
    "momentum_4w_vs_12w",
    "log_store_expanding_mean",
    "temp_dev_from_store_mean",
]


def _thanksgiving_date(year: int) -> date:
    """Return US Thanksgiving Friday (day after 4th Thursday of Nov) aligned to Walmart weeks."""
    if year == 2010:
        return date(2010, 11, 26)
    if year == 2011:
        return date(2011, 11, 25)
    if year == 2012:
        return date(2012, 11, 23)
    if year == 2013:
        return date(2013, 11, 29)
    # Generic 4th Thursday + 1 day
    nov1 = date(year, 11, 1)
    first_thu = nov1 + timedelta(days=(3 - nov1.weekday()) % 7)
    fourth_thu = first_thu + timedelta(days=21)
    return fourth_thu + timedelta(days=1)


def _damped_trend_forecast(values: np.ndarray, horizon: int, lookback: int = 12, damping: float = 0.75) -> np.ndarray:
    """Forecast slow-moving macro series using damped trailing linear slope."""
    tail = values[-min(lookback, len(values)) :]
    if len(tail) < 3:
        return np.repeat(values[-1], horizon)
    t = np.arange(len(tail), dtype=float)
    slope = float(np.polyfit(t, tail, 1)[0])
    preds = []
    cur = float(values[-1])
    for h in range(1, horizon + 1):
        cur = cur + slope * (damping**h)
        preds.append(cur)
    return np.asarray(preds, dtype=float)


def build_future_exogenous_frame(history_df: pd.DataFrame, horizon: int = 12) -> pd.DataFrame:
    """Generate leak-free future calendar, holiday, weather, and macro features for H weeks."""
    hist = history_df.sort_values(["Store", "Date"]).copy()
    last_date = hist["Date"].max()
    future_dates = [last_date + pd.Timedelta(days=7 * h) for h in range(1, horizon + 1)]

    all_holiday_dates = {d for dates_list in HOLIDAY_EVENT_DATES.values() for d in dates_list}

    rows = []
    for store_id, grp in hist.groupby("Store"):
        grp = grp.sort_values("Date").reset_index(drop=True)
        # Seasonal temperature climatology by ISO week (+/- 1 week window)
        week_temp_map = grp.groupby("WeekOfYear")["Temperature"].mean().to_dict()
        last_temp = float(grp["Temperature"].iloc[-1])
        last_week = int(grp["WeekOfYear"].iloc[-1])
        last_clim = float(week_temp_map.get(last_week, grp["Temperature"].mean()))
        temp_anomaly = last_temp - last_clim

        cpi_fc = _damped_trend_forecast(grp["CPI"].to_numpy(), horizon=horizon, lookback=16, damping=0.8)
        unemp_fc = _damped_trend_forecast(
            grp["Unemployment"].to_numpy(), horizon=horizon, lookback=16, damping=0.75
        )
        fuel_fc = _damped_trend_forecast(
            grp["Fuel_Price"].to_numpy(), horizon=horizon, lookback=8, damping=0.65
        )

        # Keep macro forecasts within realistic historical +/- bounds
        unemp_fc = np.clip(unemp_fc, 2.5, 16.0)
        fuel_fc = np.clip(fuel_fc, 1.5, 6.0)

        for h_idx, f_dt in enumerate(future_dates):
            iso_w = int(f_dt.isocalendar().week)
            # Smooth seasonal temperature lookup
            neighbor_weeks = [((iso_w - 1 + off) % 52) + 1 for off in (-1, 0, 1)]
            clim_vals = [week_temp_map[w] for w in neighbor_weeks if w in week_temp_map]
            clim = float(np.mean(clim_vals)) if clim_vals else float(grp["Temperature"].mean())
            temp_pred = clim + temp_anomaly * (0.6 ** (h_idx + 1))

            hf = 1 if f_dt.date() in all_holiday_dates else 0
            event = label_holiday_event(f_dt, hf)
            rows.append(
                {
                    "Store": int(store_id),
                    "Date": f_dt,
                    "Weekly_Sales": np.nan,
                    "Holiday_Flag": hf,
                    "Temperature": float(temp_pred),
                    "Fuel_Price": float(fuel_fc[h_idx]),
                    "CPI": float(cpi_fc[h_idx]),
                    "Unemployment": float(unemp_fc[h_idx]),
                    "Year": int(f_dt.year),
                    "Quarter": int(f_dt.quarter),
                    "Month": int(f_dt.month),
                    "Month_Name": f_dt.strftime("%b"),
                    "WeekOfYear": iso_w,
                    "DayOfYear": int(f_dt.dayofyear),
                    "Holiday_Event": event,
                    "Is_Festive_Peak": int(event in ("Thanksgiving", "Pre-Christmas Peak")),
                }
            )

    return pd.DataFrame(rows).sort_values(["Store", "Date"]).reset_index(drop=True)


def add_calendar_and_holiday_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute cyclical Fourier harmonics and exact holiday proximity features."""
    out = df.copy()
    w = out["WeekOfYear"].astype(float)
    for k in range(1, 7):
        angle = 2.0 * np.pi * k * w / 52.0
        out[f"sin_w{k}"] = np.sin(angle)
        out[f"cos_w{k}"] = np.cos(angle)

    out["Is_SuperBowl"] = (out["Holiday_Event"] == "Super Bowl").astype(float)
    out["Is_LaborDay"] = (out["Holiday_Event"] == "Labor Day").astype(float)
    out["Is_Thanksgiving"] = (out["Holiday_Event"] == "Thanksgiving").astype(float)
    out["Is_PreChristmas"] = (out["Holiday_Event"] == "Pre-Christmas Peak").astype(float)
    out["Is_ChristmasWeek"] = (out["Holiday_Event"] == "Christmas").astype(float)
    out["Is_PostHoliday_Jan"] = ((out["Month"] == 1) & (out["WeekOfYear"] <= 4)).astype(float)

    # Clipped distance to Thanksgiving and Christmas in days
    days_tg = []
    days_xm = []
    for ts in out["Date"]:
        d = ts.date()
        tg = _thanksgiving_date(d.year)
        xm = date(d.year, 12, 25)
        days_tg.append(float(np.clip((tg - d).days, -21, 35)))
        days_xm.append(float(np.clip((xm - d).days, -21, 45)))
    out["Days_To_Thanksgiving"] = days_tg
    out["Days_To_Christmas"] = days_xm
    return out


def compute_lag_features_per_store(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly backward-looking lag, rolling, and YoY trend features per store.

    Note: All lags and rolling summaries use shifted values (`shift(1)`) so row `t`
    never sees `Weekly_Sales[t]`.
    """
    out = add_calendar_and_holiday_indicators(df).sort_values(["Store", "Date"]).reset_index(drop=True)
    grouped_blocks = []

    for _, grp in out.groupby("Store", sort=False):
        g = grp.copy()
        s = g["Weekly_Sales"]
        log_s = np.log1p(s)

        for lag in (1, 2, 3, 4, 8, 13, 26, 52):
            g[f"log_lag_{lag}"] = log_s.shift(lag)

        s_shift1 = s.shift(1)
        g["log_roll_mean_4"] = np.log1p(s_shift1.rolling(4, min_periods=2).mean())
        g["log_roll_mean_12"] = np.log1p(s_shift1.rolling(12, min_periods=4).mean())
        g["log_roll_mean_26"] = np.log1p(s_shift1.rolling(26, min_periods=8).mean())
        roll_std_12 = s_shift1.rolling(12, min_periods=4).std().fillna(0.0)
        roll_mean_12 = s_shift1.rolling(12, min_periods=4).mean().replace(0.0, np.nan)
        g["roll_std_12_rel"] = (roll_std_12 / roll_mean_12).fillna(0.0)

        # Trailing 12-week YoY growth ratio: mean(t-12..t-1) / mean(t-64..t-53)
        yoy_num = s_shift1.rolling(12, min_periods=6).mean()
        yoy_den = s.shift(53).rolling(12, min_periods=6).mean()
        g["log_yoy_ratio_12w"] = np.log((yoy_num / yoy_den).clip(0.5, 2.0)).fillna(0.0)

        g["momentum_4w_vs_12w"] = (g["log_roll_mean_4"] - g["log_roll_mean_12"]).fillna(0.0)
        g["log_store_expanding_mean"] = np.log1p(s_shift1.expanding(min_periods=1).mean())

        temp_exp_mean = g["Temperature"].shift(1).expanding(min_periods=1).mean().fillna(g["Temperature"])
        g["temp_dev_from_store_mean"] = g["Temperature"] - temp_exp_mean

        grouped_blocks.append(g)

    return pd.concat(grouped_blocks, ignore_index=True).sort_values(["Store", "Date"]).reset_index(drop=True)
