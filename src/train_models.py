"""
Step 6: Model Training, Chronological Hyperparameter Tuning & Comparison
------------------------------------------------------------------------
Trains and compares:
  1. Seasonal Naive Benchmark  : Same month last year (lag_12)
  2. Decision Tree (Baseline)  : Single Decision Tree Regressor (raw & YoY diff)
  3. CatBoost (Untuned Raw)    : Default CatBoost predicting raw arrivals
  4. CatBoost (Tuned Final)    : Chronologically tuned CatBoost predicting the
                                 year-over-year change (arrivals - lag_12),
                                 added back to lag_12 to allow growth beyond
                                 training maximums (e.g., India > 60,000/month).

IMPORTANT: Zero data leakage!
  - Hyperparameter & target-strategy tuning uses ONLY data <= 2025
    (Train: 2024 -> Validate: 2025).
  - The 2026 holdout test set (Jan–Nov 2026) is NEVER seen during tuning.
  - Final models are refit on 2024–2025 and evaluated once on Jan–Nov 2026.
"""

from pathlib import Path
from datetime import datetime
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from catboost import CatBoostRegressor, Pool

from features import (
    CAT_FEATURES,
    FEATURE_COLS,
    TARGET_COL,
    build_features,
    chronological_split,
    load_cleaned_data,
    tuning_split,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate MAE, RMSE, and R² in original tourist arrival counts."""
    y_pred = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    y_true = np.asarray(y_true, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)}


def build_decision_tree_pipeline(max_depth: int = 6, min_samples_leaf: int = 10) -> Pipeline:
    """Simple baseline Decision Tree Regressor inside a preprocessing Pipeline."""
    numeric_cols = [c for c in FEATURE_COLS if c not in CAT_FEATURES]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
            ("num", "passthrough", numeric_cols),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                DecisionTreeRegressor(
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=42,
                ),
            ),
        ]
    )


def fit_and_reconstruct(
    raw_pred: np.ndarray, lag_12: np.ndarray, target_mode: str
) -> np.ndarray:
    """Convert model output back to non-negative tourist arrival counts."""
    if target_mode == "yoy_diff":
        return np.maximum(0.0, lag_12 + raw_pred)
    return np.maximum(0.0, raw_pred)


def tune_catboost_chronologically(
    sub_train: pd.DataFrame, val: pd.DataFrame
) -> tuple[dict, list[dict]]:
    """
    Tune CatBoost target strategy and hyperparameters strictly chronologically:
    sub_train (2024) -> validate on val (2025).
    """
    X_tr = sub_train[FEATURE_COLS]
    y_tr = sub_train[TARGET_COL].to_numpy(dtype=float)
    l12_tr = sub_train["lag_12"].to_numpy(dtype=float)

    X_va = val[FEATURE_COLS]
    y_va = val[TARGET_COL].to_numpy(dtype=float)
    l12_va = val["lag_12"].to_numpy(dtype=float)

    # Clear, explainable tuning grid comparing raw arrivals vs YoY residual change
    configs = [
        {"target_mode": "raw", "depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 5},
        {"target_mode": "raw", "depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 5},
        {"target_mode": "yoy_diff", "depth": 3, "learning_rate": 0.03, "l2_leaf_reg": 5},
        {"target_mode": "yoy_diff", "depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 5},
        {"target_mode": "yoy_diff", "depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 10},
        {"target_mode": "yoy_diff", "depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 10},
        {"target_mode": "yoy_diff", "depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 10},
        {"target_mode": "yoy_diff", "depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 5},
    ]

    results = []
    best = None

    print("=== CHRONOLOGICAL HYPERPARAMETER TUNING (Train: 2024 -> Val: 2025) ===\n")
    for idx, cfg in enumerate(configs, start=1):
        mode = cfg["target_mode"]
        y_tr_fit = (y_tr - l12_tr) if mode == "yoy_diff" else y_tr
        y_va_fit = (y_va - l12_va) if mode == "yoy_diff" else y_va

        train_pool = Pool(X_tr, y_tr_fit, cat_features=CAT_FEATURES)
        val_pool = Pool(X_va, y_va_fit, cat_features=CAT_FEATURES)

        model = CatBoostRegressor(
            iterations=1000,
            depth=cfg["depth"],
            learning_rate=cfg["learning_rate"],
            l2_leaf_reg=cfg["l2_leaf_reg"],
            loss_function="RMSE",
            eval_metric="RMSE",
            random_seed=42,
            verbose=0,
        )
        model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=60, verbose=False)

        raw_pred = model.predict(val_pool)
        pred_arrivals = fit_and_reconstruct(raw_pred, l12_va, mode)

        metrics = compute_metrics(y_va, pred_arrivals)
        record = {
            **cfg,
            "best_iteration": int(model.get_best_iteration()),
            **metrics,
        }
        results.append(record)
        print(
            f"  [{idx}/{len(configs)}] mode={mode:8s} depth={cfg['depth']} "
            f"lr={cfg['learning_rate']} l2={cfg['l2_leaf_reg']:2d} "
            f"best_iter={record['best_iteration']:3d} -> "
            f"Val RMSE={metrics['RMSE']:,.2f} | MAE={metrics['MAE']:,.2f} | R2={metrics['R2']:.4f}"
        )

        if best is None or metrics["RMSE"] < best["RMSE"]:
            best = record

    print(
        f"\nSelected Best CatBoost Config (by 2025 Validation RMSE): "
        f"mode={best['target_mode']}, depth={best['depth']}, "
        f"lr={best['learning_rate']}, l2={best['l2_leaf_reg']}, "
        f"best_iter={best['best_iteration']}"
    )
    return best, results


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load cleaned data and build leak-free features
    raw_df = load_cleaned_data()
    feat_df = build_features(raw_df, drop_missing_lags=True)
    train_df, test_df = chronological_split(feat_df)
    sub_train_df, val_df = tuning_split(train_df)

    # 2. Tune target strategy & CatBoost hyperparameters ONLY on 2024 -> 2025
    best_cfg, tuning_history = tune_catboost_chronologically(sub_train_df, val_df)
    target_mode = best_cfg["target_mode"]

    # 3. Refit ALL models on full training set (2024–2025) & evaluate ONCE on holdout 2026
    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL].to_numpy(dtype=float)
    l12_train = train_df["lag_12"].to_numpy(dtype=float)

    X_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL].to_numpy(dtype=float)
    l12_test = test_df["lag_12"].to_numpy(dtype=float)

    print("\n=== FINAL TRAINING (2024-2025) & HOLDOUT TEST EVALUATION (JAN-NOV 2026) ===\n")

    # 3a. Seasonal Naive Benchmark (same month last year = lag_12)
    naive_pred = l12_test.copy()
    naive_metrics = compute_metrics(y_test, naive_pred)

    # 3b. Baseline: Decision Tree Regressor (raw target, single tree)
    dt_raw_pipeline = build_decision_tree_pipeline(max_depth=10, min_samples_leaf=5)
    dt_raw_pipeline.fit(X_train, y_train)
    dt_raw_pred = np.maximum(0.0, dt_raw_pipeline.predict(X_test))
    dt_raw_metrics = compute_metrics(y_test, dt_raw_pred)
    dt_raw_train_metrics = compute_metrics(y_train, np.maximum(0.0, dt_raw_pipeline.predict(X_train)))

    # 3c. Baseline: Decision Tree Regressor (fair comparison on same YoY diff target!)
    y_train_mode = (y_train - l12_train) if target_mode == "yoy_diff" else y_train
    dt_yoy_pipeline = build_decision_tree_pipeline(max_depth=6, min_samples_leaf=10)
    dt_yoy_pipeline.fit(X_train, y_train_mode)
    dt_yoy_pred = fit_and_reconstruct(dt_yoy_pipeline.predict(X_test), l12_test, target_mode)
    dt_yoy_metrics = compute_metrics(y_test, dt_yoy_pred)
    dt_yoy_train_pred = fit_and_reconstruct(dt_yoy_pipeline.predict(X_train), l12_train, target_mode)
    dt_yoy_train_metrics = compute_metrics(y_train, dt_yoy_train_pred)

    # 3d. CatBoost Regressor (Untuned Default, raw target)
    cb_default = CatBoostRegressor(
        iterations=500,
        loss_function="RMSE",
        random_seed=42,
        verbose=0,
    )
    cb_default.fit(Pool(X_train, y_train, cat_features=CAT_FEATURES))
    cb_def_pred = np.maximum(0.0, cb_default.predict(Pool(X_test, cat_features=CAT_FEATURES)))
    cb_def_metrics = compute_metrics(y_test, cb_def_pred)

    # 3e. Tuned CatBoost Regressor (selected strategy + hyperparameters from 2025 val)
    final_iters = max(80, int(round(best_cfg["best_iteration"] * 1.1)))
    cb_tuned = CatBoostRegressor(
        iterations=final_iters,
        depth=best_cfg["depth"],
        learning_rate=best_cfg["learning_rate"],
        l2_leaf_reg=best_cfg["l2_leaf_reg"],
        loss_function="RMSE",
        random_seed=42,
        verbose=0,
    )
    cb_tuned.fit(Pool(X_train, y_train_mode, cat_features=CAT_FEATURES))

    cb_raw_out = cb_tuned.predict(Pool(X_test, cat_features=CAT_FEATURES))
    cb_pred = fit_and_reconstruct(cb_raw_out, l12_test, target_mode)
    cb_metrics = compute_metrics(y_test, cb_pred)

    cb_train_out = cb_tuned.predict(Pool(X_train, cat_features=CAT_FEATURES))
    cb_train_pred = fit_and_reconstruct(cb_train_out, l12_train, target_mode)
    cb_train_metrics = compute_metrics(y_train, cb_train_pred)

    # Top-10 countries subset evaluation (68.9% of total tourism volume)
    top10_countries = (
        raw_df.groupby("country")["arrivals"].sum().sort_values(ascending=False).head(10).index.tolist()
    )
    top10_mask = test_df["country"].isin(top10_countries).to_numpy()
    top10_naive = compute_metrics(y_test[top10_mask], naive_pred[top10_mask])
    top10_dt_raw = compute_metrics(y_test[top10_mask], dt_raw_pred[top10_mask])
    top10_dt_yoy = compute_metrics(y_test[top10_mask], dt_yoy_pred[top10_mask])
    top10_cb = compute_metrics(y_test[top10_mask], cb_pred[top10_mask])

    comparison = pd.DataFrame(
        [
            {"Model": "Seasonal Naive (lag_12)", **naive_metrics},
            {"Model": "Decision Tree (Raw Baseline)", **dt_raw_metrics},
            {"Model": "Decision Tree (YoY Diff)", **dt_yoy_metrics},
            {"Model": "CatBoost (Untuned Raw)", **cb_def_metrics},
            {"Model": "CatBoost (Tuned YoY Diff)", **cb_metrics},
        ]
    )
    print(f"Overall Holdout Test Metrics (Jan–Nov 2026, n = {len(test_df):,}):")
    print(comparison.to_string(index=False))

    print("\nOverfitting Check (Train 2024–2025 vs Test 2026):")
    print(f"  Decision Tree (Raw)     : Train R2={dt_raw_train_metrics['R2']:.4f} | Test R2={dt_raw_metrics['R2']:.4f} | Train RMSE={dt_raw_train_metrics['RMSE']:,.2f} | Test RMSE={dt_raw_metrics['RMSE']:,.2f}")
    print(f"  Decision Tree (YoY Diff): Train R2={dt_yoy_train_metrics['R2']:.4f} | Test R2={dt_yoy_metrics['R2']:.4f} | Train RMSE={dt_yoy_train_metrics['RMSE']:,.2f} | Test RMSE={dt_yoy_metrics['RMSE']:,.2f}")
    print(f"  CatBoost (Tuned Final)  : Train R2={cb_train_metrics['R2']:.4f} | Test R2={cb_metrics['R2']:.4f} | Train RMSE={cb_train_metrics['RMSE']:,.2f} | Test RMSE={cb_metrics['RMSE']:,.2f}")

    print("\nTop 10 Source Countries Holdout Metrics (Jan–Nov 2026):")
    print(f"  Seasonal Naive (lag_12) : MAE={top10_naive['MAE']:,.2f} | RMSE={top10_naive['RMSE']:,.2f} | R2={top10_naive['R2']:.4f}")
    print(f"  Decision Tree (Raw)     : MAE={top10_dt_raw['MAE']:,.2f} | RMSE={top10_dt_raw['RMSE']:,.2f} | R2={top10_dt_raw['R2']:.4f}")
    print(f"  Decision Tree (YoY Diff): MAE={top10_dt_yoy['MAE']:,.2f} | RMSE={top10_dt_yoy['RMSE']:,.2f} | R2={top10_dt_yoy['R2']:.4f}")
    print(f"  CatBoost (Tuned Final)  : MAE={top10_cb['MAE']:,.2f} | RMSE={top10_cb['RMSE']:,.2f} | R2={top10_cb['R2']:.4f}")

    # Save trained models
    joblib.dump(dt_raw_pipeline, MODELS_DIR / "decision_tree_baseline.pkl")
    joblib.dump(dt_yoy_pipeline, MODELS_DIR / "decision_tree_yoy_diff.pkl")
    cb_tuned.save_model(str(MODELS_DIR / "catboost_model.cbm"))

    # Save 2026 holdout predictions for evaluation charts and Streamlit historical check
    preds_df = test_df[["date", "year", "month", "country", "arrivals"]].copy()
    preds_df["pred_naive_lag12"] = np.round(naive_pred).astype(int)
    preds_df["pred_decision_tree_raw"] = np.round(dt_raw_pred).astype(int)
    preds_df["pred_decision_tree"] = np.round(dt_yoy_pred).astype(int)
    preds_df["pred_catboost_default"] = np.round(cb_def_pred).astype(int)
    preds_df["pred_catboost_tuned"] = np.round(cb_pred).astype(int)
    preds_df.to_csv(MODELS_DIR / "test_predictions_2026.csv", index=False)

    # Save feature importances
    fi = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "importance": cb_tuned.get_feature_importance(),
        }
    ).sort_values("importance", ascending=False)
    fi.to_csv(MODELS_DIR / "catboost_feature_importance.csv", index=False)

    # Save metadata JSON
    metadata = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "feature_cols": FEATURE_COLS,
        "cat_features": CAT_FEATURES,
        "target_col": TARGET_COL,
        "target_mode": target_mode,
        "best_catboost_params": {
            "iterations": final_iters,
            "depth": best_cfg["depth"],
            "learning_rate": best_cfg["learning_rate"],
            "l2_leaf_reg": best_cfg["l2_leaf_reg"],
            "loss_function": "RMSE",
            "random_seed": 42,
        },
        "validation_best_2025": best_cfg,
        "tuning_history_2025": tuning_history,
        "splits": {
            "sub_train": "2024-01-01 to 2024-12-01",
            "val": "2025-01-01 to 2025-12-01",
            "final_train": "2024-01-01 to 2025-12-01",
            "test": "2026-01-01 to 2026-11-01",
            "final_train_rows": len(train_df),
            "test_rows": len(test_df),
        },
        "test_metrics_2026": {
            "seasonal_naive_lag12": naive_metrics,
            "decision_tree_raw": dt_raw_metrics,
            "decision_tree_baseline": dt_yoy_metrics,
            "catboost_default": cb_def_metrics,
            "catboost_tuned": cb_metrics,
        },
        "train_metrics_2024_2025": {
            "decision_tree_raw": dt_raw_train_metrics,
            "decision_tree_baseline": dt_yoy_train_metrics,
            "catboost_tuned": cb_train_metrics,
        },
        "top10_test_metrics_2026": {
            "seasonal_naive_lag12": top10_naive,
            "decision_tree_raw": top10_dt_raw,
            "decision_tree_baseline": top10_dt_yoy,
            "catboost_tuned": top10_cb,
        },
        "latest_data_date": raw_df["date"].max().strftime("%Y-%m-%d"),
        "available_countries": sorted(raw_df[raw_df["year"] == 2026]["country"].unique().tolist()),
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved models, metadata, and 2026 predictions to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
