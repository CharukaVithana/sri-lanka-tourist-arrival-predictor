"""
Step 7: Streamlit Web Application
---------------------------------
Sri Lanka Tourist Arrival Predictor (CM4371 ML & Pattern Recognition)

Run locally:
    streamlit run app.py
"""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from catboost import CatBoostRegressor, Pool

# Ensure we can import the exact same feature builder used during training
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT / "src"))
from features import CAT_FEATURES, build_single_row_features, load_cleaned_data

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "catboost_model.cbm"
META_PATH = MODELS_DIR / "model_metadata.json"

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@st.cache_resource
def load_model_and_meta():
    """Load the trained CatBoost model and its metadata once."""
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))
    return model, meta


@st.cache_data
def load_data():
    """Load the cleaned SLTDA tourist arrivals dataset once."""
    return load_cleaned_data()


def predict_single_month(
    history_df: pd.DataFrame,
    country: str,
    target_date: pd.Timestamp,
    model: CatBoostRegressor,
    target_mode: str,
) -> tuple[float | None, float | None]:
    """
    Predict tourist arrivals for one (country, target_date) using ONLY records
    strictly before target_date. Returns (predicted_arrivals, lag_12).
    """
    X_row = build_single_row_features(history_df, country, target_date)
    lag_12 = X_row["lag_12"].iloc[0]

    if pd.isna(lag_12) or pd.isna(X_row["lag_1"].iloc[0]):
        return None, None

    raw_out = float(model.predict(Pool(X_row, cat_features=CAT_FEATURES))[0])
    if target_mode == "yoy_diff":
        pred = max(0.0, float(lag_12) + raw_out)
    else:
        pred = max(0.0, raw_out)
    return pred, float(lag_12)


def forecast_country(
    raw_df: pd.DataFrame,
    country: str,
    target_date: pd.Timestamp,
    model: CatBoostRegressor,
    target_mode: str,
) -> tuple[list[dict], float | None, str]:
    """
    Produce either:
      - Historical backtest check (if target_date <= latest actual date)
      - Direct 1-step forecast (if target_date is Dec 2026)
      - Recursive month-by-month forecast (if target_date >= Jan 2027)
    """
    latest_date = raw_df["date"].max()
    target_date = pd.Timestamp(target_date).replace(day=1)

    if target_date <= latest_date:
        pred, lag_12 = predict_single_month(raw_df, country, target_date, model, target_mode)
        if pred is None:
            return [], None, "insufficient_history"
        return ([{"date": target_date, "predicted": int(round(pred))}], lag_12, "historical")

    # Forward forecasting (1-step for Dec 2026, recursive for 2027)
    work_df = raw_df[raw_df["country"] == country][["date", "country", "arrivals"]].copy()
    path = []
    cur_date = (latest_date + pd.DateOffset(months=1)).replace(day=1)
    last_lag_12 = None

    while cur_date <= target_date:
        pred, lag_12 = predict_single_month(work_df, country, cur_date, model, target_mode)
        if pred is None:
            return [], None, "insufficient_history"
        pred_int = int(round(pred))
        path.append({"date": cur_date, "predicted": pred_int})
        last_lag_12 = lag_12

        # Append prediction so the next recursive step uses it as a past lag
        new_row = pd.DataFrame([{"date": cur_date, "country": country, "arrivals": float(pred_int)}])
        work_df = pd.concat([work_df, new_row], ignore_index=True)
        cur_date = (cur_date + pd.DateOffset(months=1)).replace(day=1)

    mode_label = "direct_forecast" if len(path) == 1 else "recursive_forecast"
    return path, last_lag_12, mode_label


def main() -> None:
    st.set_page_config(
        page_title="Sri Lanka Tourist Arrival Predictor",
        page_icon="🇱🇰",
        layout="wide",
    )

    model, meta = load_model_and_meta()
    raw_df = load_data()

    # Header
    st.title("🇱🇰 Sri Lanka Tourist Arrival Predictor")
    st.markdown(
        "Predict expected monthly international tourist arrivals to Sri Lanka using a **tuned CatBoost Regressor** "
        "trained on official **SLTDA** data (January 2023 – November 2026)."
    )

    # Sidebar inputs
    st.sidebar.header("Prediction Inputs")
    countries = meta["available_countries"]
    default_idx = countries.index("India") if "India" in countries else 0

    selected_country = st.sidebar.selectbox("Select Country", options=countries, index=default_idx)
    selected_year = st.sidebar.selectbox("Select Year", options=[2026, 2027, 2025, 2024], index=0)
    default_month_idx = 11 if selected_year == 2026 else 0  # Default: Dec 2026 (next unseen month!)
    selected_month_name = st.sidebar.selectbox("Select Month", options=MONTH_NAMES, index=default_month_idx)
    selected_month = MONTH_NAMES.index(selected_month_name) + 1

    predict_btn = st.sidebar.button("Predict Tourist Arrivals", type="primary", use_container_width=True)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "**Data Source:** [SLTDA](https://sltda.gov.lk/index.php/en/tourist-arrivals-from-all-countries)\n\n"
        "**Published Dataset:** [Kaggle](https://www.kaggle.com/datasets/charukavithana1/sri-lanka-monthly-tourist-arrivals-2023-2026)\n\n"
        "**Latest Actual Month:** Nov 2026"
    )

    target_date = pd.Timestamp(year=selected_year, month=selected_month, day=1)

    # Run prediction when button clicked (or on first load for immediate clarity)
    if predict_btn or "initialized" not in st.session_state:
        st.session_state["initialized"] = True
        st.session_state["last_selection"] = (selected_country, target_date)

    sel_country, sel_date = st.session_state["last_selection"]
    sel_month_label = f"{MONTH_NAMES[sel_date.month - 1]} {sel_date.year}"

    path, lag_12, forecast_mode = forecast_country(
        raw_df, sel_country, sel_date, model, meta["target_mode"]
    )

    st.subheader(f"Prediction for **{sel_country}** — **{sel_month_label}**")

    if forecast_mode == "insufficient_history":
        st.warning(
            f"Not enough consecutive prior-year history to generate a year-over-year forecast for "
            f"**{sel_country}** in **{sel_month_label}** (some countries were absent from SLTDA reports in specific years). "
            "Please select another country or month."
        )
    else:
        predicted_val = path[-1]["predicted"]
        diff_vs_last_year = predicted_val - int(round(lag_12))
        pct_change = ((predicted_val - lag_12) / lag_12 * 100.0) if lag_12 > 0 else None
        pct_str = f"{pct_change:+.1f}% YoY" if pct_change is not None else "N/A (last year = 0)"

        # Mode banner
        if forecast_mode == "direct_forecast":
            st.success("Forecast Mode: **Direct 1-Step Forecast** (uses actual SLTDA records up to Nov 2026).")
        elif forecast_mode == "recursive_forecast":
            st.info(
                f"Forecast Mode: **Multi-Step Recursive Forecast ({len(path)} months ahead)** — "
                "each predicted month is fed forward as input for the next month. Uncertainty grows further into the future."
            )
        else:
            st.info(
                "Mode: **Historical Backtest Comparison** — this month already exists in the SLTDA dataset, "
                "so the prediction uses strictly earlier months and is compared against the actual count."
            )

        # KPI cards
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Predicted Arrivals", f"{predicted_val:,}")
        c2.metric("Same Month Last Year", f"{int(round(lag_12)):,}")
        c3.metric("Expected Change", f"{diff_vs_last_year:+,}", delta=pct_str)

        if forecast_mode == "historical":
            actual_row = raw_df[(raw_df["country"] == sel_country) & (raw_df["date"] == sel_date)]
            if not actual_row.empty:
                actual_val = int(actual_row["arrivals"].iloc[0])
                abs_err = abs(actual_val - predicted_val)
                c4.metric("Actual Arrivals", f"{actual_val:,}", delta=f"Error: {abs_err:,}", delta_color="off")
        else:
            c4.metric("Model Test R² (2026)", f"{meta['test_metrics_2026']['catboost_tuned']['R2']:.4f}")

        # Interactive charts side by side
        col_left, col_right = st.columns([1.45, 1.0])

        with col_left:
            hist_country = raw_df[raw_df["country"] == sel_country].sort_values("date")
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=hist_country["date"],
                    y=hist_country["arrivals"],
                    mode="lines+markers",
                    name="Actual Arrivals (SLTDA)",
                    line=dict(color="#1D3557", width=2.5),
                    marker=dict(size=5),
                )
            )
            if forecast_mode in ("direct_forecast", "recursive_forecast"):
                last_actual_pt = hist_country.iloc[-1]
                fx = [last_actual_pt["date"]] + [p["date"] for p in path]
                fy = [last_actual_pt["arrivals"]] + [p["predicted"] for p in path]
                fig_trend.add_trace(
                    go.Scatter(
                        x=fx,
                        y=fy,
                        mode="lines+markers",
                        name="Forecast (CatBoost)",
                        line=dict(color="#2A9D8F", width=2.5, dash="dash"),
                        marker=dict(size=7, symbol="diamond"),
                    )
                )
            # Highlight selected target month
            fig_trend.add_trace(
                go.Scatter(
                    x=[sel_date],
                    y=[predicted_val],
                    mode="markers",
                    name=f"Selected: {sel_month_label}",
                    marker=dict(color="#E76F51", size=13, symbol="star"),
                )
            )
            fig_trend.update_layout(
                title=f"{sel_country}: Historical Arrivals & Forecast",
                xaxis_title="Month",
                yaxis_title="Tourist Arrivals",
                hovermode="x unified",
                height=390,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_trend, use_container_width=True)

        with col_right:
            season_avg = (
                hist_country.groupby("month")["arrivals"].mean().reindex(range(1, 13)).fillna(0)
            )
            bar_colors = [
                "#E76F51" if m == sel_date.month else "#457B9D" for m in range(1, 13)
            ]
            fig_season = go.Figure(
                go.Bar(
                    x=MONTH_SHORT,
                    y=season_avg.values.round(0),
                    marker_color=bar_colors,
                    text=[f"{int(round(v)):,}" for v in season_avg.values],
                    textposition="outside",
                )
            )
            fig_season.update_layout(
                title=f"{sel_country}: Average Seasonality (2023–2026)",
                xaxis_title="Month",
                yaxis_title="Avg Monthly Arrivals",
                height=390,
                yaxis=dict(range=[0, max(season_avg.max() * 1.2, 10)]),
            )
            st.plotly_chart(fig_season, use_container_width=True)

    # Expandable model evaluation & transparency section
    with st.expander("View Model Performance & Methodology Details"):
        tm = meta["test_metrics_2026"]
        perf_df = pd.DataFrame(
            [
                {"Model": "Seasonal Naive (lag_12)", **tm["seasonal_naive_lag12"]},
                {"Model": "Decision Tree (Raw Baseline)", **tm["decision_tree_raw"]},
                {"Model": "Decision Tree (YoY Diff)", **tm["decision_tree_baseline"]},
                {"Model": "CatBoost (Untuned Raw)", **tm["catboost_default"]},
                {"Model": "CatBoost (Tuned YoY Diff) ★", **tm["catboost_tuned"]},
            ]
        )
        st.markdown("**Untouched Holdout Test Set Performance (Jan–Nov 2026, n = 2,123):**")
        st.dataframe(perf_df, hide_index=True, use_container_width=True)
        st.caption(
            f"**Selected Model:** Tuned CatBoost Regressor predicting year-over-year change (`arrivals - lag_12`) "
            f"reconstructed as `max(0, lag_12 + predicted_change)`. "
            f"Best parameters tuned chronologically (2024 → 2025): `{meta['best_catboost_params']}`."
        )


if __name__ == "__main__":
    main()
