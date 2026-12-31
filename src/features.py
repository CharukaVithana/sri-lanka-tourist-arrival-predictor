"""
Step 5: Leak-Free Feature Engineering & Chronological Split
-----------------------------------------------------------
Builds time-based features strictly from PAST observations (no data leakage)
so both training and the Streamlit app use the exact same preprocessing logic.

Features created for each (country, year, month):
  - country         : categorical country name (native support in CatBoost)
  - month           : integer month (1-12)
  - quarter         : calendar quarter (1-4)
  - month_sin       : cyclical encoding sin(2 * pi * month / 12)
  - month_cos       : cyclical encoding cos(2 * pi * month / 12)
  - lag_1           : arrivals 1 month ago (same country)
  - lag_2           : arrivals 2 months ago (same country)
  - lag_3           : arrivals 3 months ago (same country)
  - lag_12          : arrivals 12 months ago (same month last year)
  - rolling_mean_3  : average arrivals of the previous 3 months (shifted by 1!)
  - rolling_mean_6  : average arrivals of the previous 6 months (shifted by 1!)
  - yoy_diff_lag1   : recent 1-month change vs same month previous year (lag_1 - lag_13)

Chronological splits (NEVER random split for time-series data):
  - Train set       : dates up to 2025-12-01 (for final model)
  - Holdout Test    : 2026-01-01 to 2026-11-01 (untouched during tuning!)
  - Tuning Split    : Train <= 2024-12-01 -> Validate 2025-01-01 to 2025-12-01
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "data" / "processed" / "cleaned_tourist_arrivals.csv"

FEATURE_COLS = [
    "country",
    "month",
    "quarter",
    "month_sin",
    "month_cos",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_12",
    "rolling_mean_3",
    "rolling_mean_6",
    "yoy_diff_lag1",
]

CAT_FEATURES = ["country"]
TARGET_COL = "arrivals"

# Chronological split boundaries
VAL_START = pd.Timestamp("2025-01-01")
VAL_END = pd.Timestamp("2025-12-01")
TEST_START = pd.Timestamp("2026-01-01")


def load_cleaned_data(csv_path: Path = DATA_CSV) -> pd.DataFrame:
    """Load the cleaned long-format tourist arrivals dataset."""
    df = pd.read_csv(csv_path, parse_dates=["date"])
    return df.sort_values(["country", "date"]).reset_index(drop=True)


def build_features(df: pd.DataFrame, drop_missing_lags: bool = True) -> pd.DataFrame:
    """
    Create strictly past-only lag, rolling, and cyclical calendar features.

    Important: To prevent misalignment when a country is missing from an entire
    year (e.g., Micronesia missing in 2025), lags are shifted by actual CALENDAR
    months (using a monthly date reindex per country), NOT blindly by row index.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["country", "date"]).reset_index(drop=True)

    # Create a lookup table mapping (country, date) -> arrivals for exact calendar lags
    lookup = out.set_index(["country", "date"])["arrivals"]

    def get_lag(months_back: int) -> pd.Series:
        lag_dates = out["date"] - pd.DateOffset(months=months_back)
        keys = pd.MultiIndex.from_arrays([out["country"], lag_dates])
        return pd.Series(lookup.reindex(keys).to_numpy(dtype=float), index=out.index)

    # Calendar features (known in advance for any future month)
    out["month"] = out["date"].dt.month.astype(int)
    out["year"] = out["date"].dt.year.astype(int)
    out["quarter"] = out["date"].dt.quarter.astype(int)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)

    # Exact calendar-month lag features (STRICTLY past months only!)
    out["lag_1"] = get_lag(1)
    out["lag_2"] = get_lag(2)
    out["lag_3"] = get_lag(3)
    out["lag_12"] = get_lag(12)
    lag_13 = get_lag(13)

    # Rolling means computed only from past lags (strictly before month t)
    out["rolling_mean_3"] = out[["lag_1", "lag_2", "lag_3"]].mean(axis=1, skipna=False)
    lag_4 = get_lag(4)
    lag_5 = get_lag(5)
    lag_6 = get_lag(6)
    out["rolling_mean_6"] = pd.concat(
        [out["lag_1"], out["lag_2"], out["lag_3"], lag_4, lag_5, lag_6], axis=1
    ).mean(axis=1, skipna=False)

    # Recent year-over-year growth momentum known 1 month before prediction
    out["yoy_diff_lag1"] = out["lag_1"] - lag_13

    if drop_missing_lags:
        # Keep rows where core lag features exist (from Feb 2024 onward for yoy_diff_lag1,
        # or Jan 2024 onward if we fill missing yoy_diff_lag1 only when unavailable).
        # Here we require lag_1, lag_2, lag_3, lag_12 so all models get clean history.
        out = out.dropna(subset=["lag_1", "lag_2", "lag_3", "lag_12"]).reset_index(drop=True)
        # For Jan 2024 rows where lag_13 (Dec 2022) doesn't exist, fill yoy_diff_lag1 = 0
        # or rolling_mean_6 using available past months.
        # Better: fill only missing rolling_mean_6 with rolling_mean_3, and yoy_diff_lag1 with NaN->0
        # ONLY for Jan 2024 boundary (still zero future leakage!).
        out["rolling_mean_6"] = out["rolling_mean_6"].fillna(out["rolling_mean_3"])
        out["yoy_diff_lag1"] = out["yoy_diff_lag1"].fillna(0.0)

    return out


def build_single_row_features(history_df: pd.DataFrame, country: str, target_date: pd.Timestamp) -> pd.DataFrame:
    """
    Build the exact single-row feature DataFrame for predicting (country, target_date)
    using ONLY records in history_df with date < target_date.
    Used by the Streamlit app so inference matches training identically.
    """
    target_date = pd.Timestamp(target_date).replace(day=1)
    past = history_df[(history_df["country"] == country) & (history_df["date"] < target_date)].copy()
    series = past.set_index("date")["arrivals"].to_dict()

    def lag_val(months_back: int):
        d = (target_date - pd.DateOffset(months=months_back)).replace(day=1)
        return float(series[d]) if d in series else np.nan

    lag_1 = lag_val(1)
    lag_2 = lag_val(2)
    lag_3 = lag_val(3)
    lag_4 = lag_val(4)
    lag_5 = lag_val(5)
    lag_6 = lag_val(6)
    lag_12 = lag_val(12)
    lag_13 = lag_val(13)

    past_3 = [v for v in [lag_1, lag_2, lag_3] if not np.isnan(v)]
    past_6 = [v for v in [lag_1, lag_2, lag_3, lag_4, lag_5, lag_6] if not np.isnan(v)]

    rolling_mean_3 = float(np.mean(past_3)) if past_3 else np.nan
    rolling_mean_6 = float(np.mean(past_6)) if past_6 else rolling_mean_3
    yoy_diff_lag1 = (lag_1 - lag_13) if (not np.isnan(lag_1) and not np.isnan(lag_13)) else 0.0

    month = target_date.month
    quarter = (month - 1) // 3 + 1

    row = {
        "country": country,
        "month": month,
        "quarter": quarter,
        "month_sin": float(np.sin(2 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2 * np.pi * month / 12.0)),
        "lag_1": lag_1,
        "lag_2": lag_2,
        "lag_3": lag_3,
        "lag_12": lag_12,
        "rolling_mean_3": rolling_mean_3,
        "rolling_mean_6": rolling_mean_6,
        "yoy_diff_lag1": yoy_diff_lag1,
    }
    return pd.DataFrame([row])[FEATURE_COLS]


def chronological_split(feat_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into final Train (<= 2025-12) and untouched Holdout Test (>= 2026-01)."""
    train = feat_df[feat_df["date"] < TEST_START].copy().reset_index(drop=True)
    test = feat_df[feat_df["date"] >= TEST_START].copy().reset_index(drop=True)
    return train, test


def tuning_split(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split training data chronologically for hyperparameter tuning (2024 -> 2025)."""
    sub_train = train_df[train_df["date"] < VAL_START].copy().reset_index(drop=True)
    val = train_df[(train_df["date"] >= VAL_START) & (train_df["date"] <= VAL_END)].copy().reset_index(drop=True)
    return sub_train, val


if __name__ == "__main__":
    raw_df = load_cleaned_data()
    feat_df = build_features(raw_df, drop_missing_lags=True)
    train_df, test_df = chronological_split(feat_df)
    sub_train_df, val_df = tuning_split(train_df)

    print("=== FEATURE ENGINEERING & CHRONOLOGICAL SPLIT SUMMARY ===")
    print(f"Raw cleaned rows         : {len(raw_df):,}")
    print(f"Feature-ready rows       : {len(feat_df):,} ({feat_df['date'].min().date()} to {feat_df['date'].max().date()})")
    print(f"Missing values in features: {int(feat_df[FEATURE_COLS].isna().sum().sum())}")
    print(f"\nChronological Splits:")
    print(f"  - Tuning sub-train     : {len(sub_train_df):,} rows ({sub_train_df['date'].min().date()} to {sub_train_df['date'].max().date()})")
    print(f"  - Tuning validation    : {len(val_df):,} rows ({val_df['date'].min().date()} to {val_df['date'].max().date()})")
    print(f"  - Final train (<=2025) : {len(train_df):,} rows ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
    print(f"  - Holdout test (2026)  : {len(test_df):,} rows ({test_df['date'].min().date()} to {test_df['date'].max().date()})")
    print(f"\nFeatures ({len(FEATURE_COLS)}): {FEATURE_COLS}")
    print("\nSample rows (India, first 3 feature-ready months):")
    print(
        feat_df[feat_df["country"] == "India"][["date", "country", "month", "lag_1", "lag_12", "rolling_mean_3", "arrivals"]]
        .head(3)
        .to_string(index=False)
    )
