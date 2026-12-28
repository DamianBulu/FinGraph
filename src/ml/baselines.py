# src/ml/baselines.py
#
# Evaluates tabular baselines for 5-day forward realized volatility (target_vol_5d)
# on the strict chronological test set (2023-02-06 -> 2023-12-29), with hyperparameter
# tuning performed strictly on the validation set (no leakage, no shuffling):
#   - B1: Naive Persistence (predict target_vol_5d = hist_vol_5d)
#   - B2: Ridge Regression (tuned alpha, Price-only vs. Price + Sentiment)
#   - B3: Decision Tree Regressor (tuned max_depth & min_samples_leaf)
#   - B4: XGBoost Regressor (tuned max_depth & learning_rate + early stopping on Val)
#
# Saves the summary table to data/baselines_results.csv.
# Run with: python -m src.ml.baselines

from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import DATA_DIR

TARGET_COL = "target_vol_5d"

PRICE_FEATURES = [
    "log_return",
    "hist_vol_5d",
    "hist_vol_10d",
]

NEWS_FEATURES = [
    "news_count_log",
    "has_news",
    "sent_mean",
    "sent_pos_mean",
    "sent_neg_mean",
    "sent_abs",
    "sent_mean_3d",
]

ALL_FEATURES = PRICE_FEATURES + NEWS_FEATURES


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def tune_ridge(X_train, y_train, X_val, y_val):
    alphas = [0.1, 1.0, 10.0, 50.0, 100.0, 500.0]
    best_model = None
    best_rmse = float("inf")
    best_params = {}

    for alpha in alphas:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ])
        model.fit(X_train, y_train)
        val_rmse = float(np.sqrt(mean_squared_error(y_val, model.predict(X_val))))
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_model = model
            best_params = {"alpha": alpha}

    return best_model, best_params, best_rmse


def tune_decision_tree(X_train, y_train, X_val, y_val):
    max_depths = [3, 5, 7, 10, None]
    min_samples_leaves = [10, 25, 50, 100]
    best_model = None
    best_rmse = float("inf")
    best_params = {}

    for max_depth, min_samples_leaf in product(max_depths, min_samples_leaves):
        model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
        )
        model.fit(X_train, y_train)
        val_rmse = float(np.sqrt(mean_squared_error(y_val, model.predict(X_val))))
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_model = model
            best_params = {
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
            }

    return best_model, best_params, best_rmse


def tune_xgboost(X_train, y_train, X_val, y_val):
    from xgboost import XGBRegressor

    max_depths = [3, 4, 6]
    learning_rates = [0.01, 0.03, 0.05]
    best_model = None
    best_rmse = float("inf")
    best_params = {}

    for max_depth, lr in product(max_depths, learning_rates):
        model = XGBRegressor(
            n_estimators=500,
            max_depth=max_depth,
            learning_rate=lr,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            early_stopping_rounds=30,
            eval_metric="rmse",
            n_jobs=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        val_rmse = float(np.sqrt(mean_squared_error(y_val, model.predict(X_val))))
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_model = model
            best_params = {
                "max_depth": max_depth,
                "learning_rate": lr,
                "best_iter": model.best_iteration,
            }

    return best_model, best_params, best_rmse


def run_baselines() -> pd.DataFrame:
    dataset_path = DATA_DIR / "dataset.parquet"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing {dataset_path}. Run build_dataset first.")

    df = pd.read_parquet(dataset_path)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    y_train = train_df[TARGET_COL].values
    y_val = val_df[TARGET_COL].values
    y_test = test_df[TARGET_COL].values

    print(f"Loaded dataset: train={len(train_df):,} | val={len(val_df):,} | test={len(test_df):,}\n")

    results = []
    feature_sets = [("Price_only", PRICE_FEATURES), ("Price+Sentiment", ALL_FEATURES)]

    # 1. B1: Naive Persistence (target_vol_5d ≈ hist_vol_5d)
    val_rmse_naive = float(np.sqrt(mean_squared_error(y_val, val_df["hist_vol_5d"].values)))
    m = compute_metrics(y_test, test_df["hist_vol_5d"].values)
    results.append({
        "Model": "B1_Naive_Persistence",
        "Features": "hist_vol_5d",
        "Val_RMSE": val_rmse_naive,
        **m,
        "Best_Params": "-",
    })

    # 2. B2: Ridge Regression (tuned on Val)
    for label, cols in feature_sets:
        model, best_params, val_rmse = tune_ridge(
            train_df[cols].values, y_train, val_df[cols].values, y_val
        )
        m = compute_metrics(y_test, model.predict(test_df[cols].values))
        results.append({
            "Model": f"B2_Ridge_{label}",
            "Features": label,
            "Val_RMSE": val_rmse,
            **m,
            "Best_Params": str(best_params),
        })

    # 3. B3: Decision Tree Regressor (tuned on Val)
    for label, cols in feature_sets:
        model, best_params, val_rmse = tune_decision_tree(
            train_df[cols].values, y_train, val_df[cols].values, y_val
        )
        m = compute_metrics(y_test, model.predict(test_df[cols].values))
        results.append({
            "Model": f"B3_DecisionTree_{label}",
            "Features": label,
            "Val_RMSE": val_rmse,
            **m,
            "Best_Params": str(best_params),
        })

    # 4. B4: XGBoost Regressor (tuned on Val, if installed)
    try:
        for label, cols in feature_sets:
            model, best_params, val_rmse = tune_xgboost(
                train_df[cols].values, y_train, val_df[cols].values, y_val
            )
            m = compute_metrics(y_test, model.predict(test_df[cols].values))
            results.append({
                "Model": f"B4_XGBoost_{label}",
                "Features": label,
                "Val_RMSE": val_rmse,
                **m,
                "Best_Params": str(best_params),
            })
    except ImportError:
        print("[INFO] xgboost is not installed. Skipping B4_XGBoost. (Install with: pip install xgboost)")

    results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)

    output_path = DATA_DIR / "baselines_results.csv"
    results_df.to_csv(output_path, index=False)

    print("--- Test Set Results (sorted by Test RMSE, lower is better) ---")
    print(results_df.to_string(index=False))
    print(f"\nSaved results to: {output_path}")

    return results_df


if __name__ == "__main__":
    run_baselines()
