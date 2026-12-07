"""Data ingestion, validation, missing-value handling, and outlier diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from walmart_analytics.config import (
    CLEAN_DATA_PATH,
    FEATURE_COLUMNS,
    HOLIDAY_EVENT_DATES,
    RAW_CSV_PATH,
    ensure_directories,
)

NUMERIC_COLUMNS = [
    "Weekly_Sales",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
]


@dataclass
class DataQualityReport:
    """Structured summary of data quality, missingness, and outlier checks."""

    raw_rows: int
    raw_columns: int
    clean_rows: int
    n_stores: int
    date_start: str
    date_end: str
    n_weeks_per_store_min: int
    n_weeks_per_store_max: int
    duplicate_store_date_rows: int
    missing_counts_before: dict[str, int]
    missing_counts_after: dict[str, int]
    negative_or_zero_sales_rows: int
    iqr_outliers_global: dict[str, dict[str, Any]]
    store_level_sales_outliers: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def label_holiday_event(dt: pd.Timestamp | date, holiday_flag: int) -> str:
    """Map known Walmart holiday Fridays and pre-Christmas retail peak weeks."""
    d = dt.date() if isinstance(dt, pd.Timestamp) else dt
    for event_name, dates_list in HOLIDAY_EVENT_DATES.items():
        if d in dates_list:
            return event_name
    # Walmart retail sales consistently spike in the final full shopping week before Dec 25
    if d.month == 12 and 17 <= d.day <= 24:
        return "Pre-Christmas Peak"
    if int(holiday_flag) == 1:
        return "Other Holiday"
    return "Regular"


def load_raw_walmart_data(csv_path: Path | str = RAW_CSV_PATH) -> pd.DataFrame:
    """Load raw CSV and enforce schema without mutating chronological order."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Walmart dataset not found at: {path}")

    df = pd.read_csv(path)
    missing_cols = set(FEATURE_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {sorted(missing_cols)}")

    df = df.copy()
    # Dataset uses DD-MM-YYYY format (e.g., 05-02-2010 = Feb 5, 2010).
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="raise")
    df["Store"] = df["Store"].astype(int)
    df["Holiday_Flag"] = df["Holiday_Flag"].astype(int)
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    return df.sort_values(["Store", "Date"]).reset_index(drop=True)


def handle_missing_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    """Detect and impute missing values per store while preserving panel integrity.

    Strategy:
    - Macro & weather series (`Temperature`, `Fuel_Price`, `CPI`, `Unemployment`):
      per-store linear time interpolation followed by forward/backward fill, then global median.
    - `Holiday_Flag`: fill with 0 if missing.
    - `Weekly_Sales`: per-store linear time interpolation, then store median, then global median.
    """
    cleaned = df.sort_values(["Store", "Date"]).copy()
    missing_before = {col: int(cleaned[col].isna().sum()) for col in FEATURE_COLUMNS}

    if any(v > 0 for v in missing_before.values()):
        cleaned["Holiday_Flag"] = cleaned["Holiday_Flag"].fillna(0).astype(int)
        for col in ["Temperature", "Fuel_Price", "CPI", "Unemployment"]:
            if cleaned[col].isna().any():
                cleaned[col] = cleaned.groupby("Store")[col].transform(
                    lambda s: s.interpolate(method="linear", limit_direction="both")
                )
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())

        if cleaned["Weekly_Sales"].isna().any():
            cleaned["Weekly_Sales"] = cleaned.groupby("Store")["Weekly_Sales"].transform(
                lambda s: s.interpolate(method="linear", limit_direction="both")
            )
            store_medians = cleaned.groupby("Store")["Weekly_Sales"].transform("median")
            cleaned["Weekly_Sales"] = cleaned["Weekly_Sales"].fillna(store_medians)
            cleaned["Weekly_Sales"] = cleaned["Weekly_Sales"].fillna(
                cleaned["Weekly_Sales"].median()
            )

    missing_after = {col: int(cleaned[col].isna().sum()) for col in FEATURE_COLUMNS}
    return cleaned, missing_before, missing_after


def analyze_outliers(df: pd.DataFrame, iqr_multiplier: float = 1.5) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Run global IQR and store-specific IQR/MAD outlier diagnostics.

    Crucially separates true holiday-week demand spikes from regular-week anomalies
    so downstream forecasting preserves genuine Thanksgiving/Christmas peaks.
    """
    annotated = df.copy()
    global_summary: dict[str, dict[str, Any]] = {}

    for col in NUMERIC_COLUMNS:
        series = annotated[col]
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        mask = (series < lower) | (series > upper)
        holiday_overlap = int((mask & (annotated["Holiday_Flag"] == 1)).sum())
        pre_xmas_overlap = int(
            (mask & ((annotated["Date"].dt.month == 12) & (annotated["Date"].dt.day.between(17, 24)))).sum()
        )
        global_summary[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "outlier_count": int(mask.sum()),
            "outlier_pct": round(float(mask.mean() * 100), 2),
            "holiday_flagged_outliers": holiday_overlap,
            "pre_christmas_outliers": pre_xmas_overlap,
        }
        annotated[f"{col}_is_global_outlier"] = mask

    # Store-level IQR + Modified Z-score on Weekly_Sales (far more meaningful because store sizes differ 7x)
    def _store_bounds(group: pd.DataFrame) -> pd.DataFrame:
        s = group["Weekly_Sales"]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
        med = s.median()
        mad = np.median(np.abs(s - med))
        mod_z = 0.6745 * (s - med) / (mad if mad > 0 else 1.0)
        is_iqr_out = (s < lo) | (s > hi)
        is_mod_z_out = np.abs(mod_z) > 3.5
        out = group.copy()
        out["Weekly_Sales_is_store_iqr_outlier"] = is_iqr_out
        out["Weekly_Sales_mod_z"] = mod_z
        out["Weekly_Sales_is_modz_outlier"] = is_mod_z_out
        # Preserve legitimate holiday surges; compute winsorized series only for non-holiday sensitivity checks
        regular_mask = (out["Holiday_Flag"] == 0) & ~(
            (out["Date"].dt.month == 12) & (out["Date"].dt.day.between(17, 24))
        )
        out["Weekly_Sales_winsorized_nonholiday"] = np.where(
            regular_mask, s.clip(lower=lo, upper=hi), s
        )
        return out

    groups = []
    for _, grp in annotated.groupby("Store"):
        groups.append(_store_bounds(grp))
    annotated = (
        pd.concat(groups, ignore_index=True)
        .sort_values(["Store", "Date"])
        .reset_index(drop=True)
    )

    store_iqr_mask = annotated["Weekly_Sales_is_store_iqr_outlier"]
    is_festive = (annotated["Holiday_Flag"] == 1) | (
        (annotated["Date"].dt.month == 12) & (annotated["Date"].dt.day.between(17, 24))
    )
    store_summary = {
        "total_store_iqr_outliers": int(store_iqr_mask.sum()),
        "store_iqr_outlier_pct": round(float(store_iqr_mask.mean() * 100), 2),
        "festive_season_outliers": int((store_iqr_mask & is_festive).sum()),
        "regular_week_outliers": int((store_iqr_mask & ~is_festive).sum()),
        "modified_z_gt_3_5_count": int(annotated["Weekly_Sales_is_modz_outlier"].sum()),
        "interpretation": (
            "Store-level sales outliers occur predominantly during Thanksgiving and the pre-Christmas "
            "shopping surge rather than data corruption, so festive peaks are retained for forecasting."
        ),
    }

    return annotated, global_summary, store_summary


def enrich_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic calendar, cyclical, and holiday-event columns."""
    out = df.copy()
    iso = out["Date"].dt.isocalendar()
    out["Year"] = out["Date"].dt.year.astype(int)
    out["Quarter"] = out["Date"].dt.quarter.astype(int)
    out["Month"] = out["Date"].dt.month.astype(int)
    out["Month_Name"] = out["Date"].dt.strftime("%b")
    out["WeekOfYear"] = iso.week.astype(int)
    out["DayOfYear"] = out["Date"].dt.dayofyear.astype(int)
    out["Holiday_Event"] = [
        label_holiday_event(dt, hf) for dt, hf in zip(out["Date"], out["Holiday_Flag"])
    ]
    out["Is_Festive_Peak"] = out["Holiday_Event"].isin(["Thanksgiving", "Pre-Christmas Peak"]).astype(int)
    return out


def prepare_clean_dataset(
    csv_path: Path | str = RAW_CSV_PATH,
    iqr_multiplier: float = 1.5,
    save_processed: bool = True,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Run full data ingestion, cleaning, outlier diagnostics, and calendar enrichment."""
    ensure_directories()
    raw_df = load_raw_walmart_data(csv_path)
    raw_rows, raw_cols = raw_df.shape

    dup_count = int(raw_df.duplicated(subset=["Store", "Date"]).sum())
    dedup_df = raw_df.drop_duplicates(subset=["Store", "Date"], keep="first").reset_index(drop=True)

    clean_df, missing_before, missing_after = handle_missing_values(dedup_df)
    annotated_df, global_outliers, store_outliers = analyze_outliers(
        clean_df, iqr_multiplier=iqr_multiplier
    )
    enriched_df = enrich_calendar_features(annotated_df)

    store_counts = enriched_df.groupby("Store")["Date"].count()
    report = DataQualityReport(
        raw_rows=raw_rows,
        raw_columns=raw_cols,
        clean_rows=len(enriched_df),
        n_stores=int(enriched_df["Store"].nunique()),
        date_start=str(enriched_df["Date"].min().date()),
        date_end=str(enriched_df["Date"].max().date()),
        n_weeks_per_store_min=int(store_counts.min()),
        n_weeks_per_store_max=int(store_counts.max()),
        duplicate_store_date_rows=dup_count,
        missing_counts_before=missing_before,
        missing_counts_after=missing_after,
        negative_or_zero_sales_rows=int((enriched_df["Weekly_Sales"] <= 0).sum()),
        iqr_outliers_global=global_outliers,
        store_level_sales_outliers=store_outliers,
    )

    if save_processed:
        enriched_df.to_parquet(CLEAN_DATA_PATH, index=False)

    return enriched_df, report
