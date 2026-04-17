"""
model.py -- Train a LightGBM steamer classifier with walk-forward validation.

Usage:
    python -m src.model

Reads:  data/features/training_set.parquet
Writes: models/steamer_lgbm_<timestamp>.txt  (LightGBM booster)
        results/model_report_<timestamp>.json
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy  as np
import polars as pl

try:
    import lightgbm as lgb
except ImportError:
    lgb = None  # optional at import time; required to train

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from . import config


# Features the model uses. Anything not in this list is treated as metadata.
FEATURE_COLS = [
    "minutes_before_off",
    "ltp",
    "ltp_change_5m",
    "ltp_change_15m",
    "ltp_velocity_per_min",
    "spread_price",
    "spread_ticks",
    "order_book_imbalance",
    "back_size",
    "lay_size",
    "traded_volume",
    "tv_2m_delta",
    "tv_rate_per_min_2m",
    "market_rank",
    "implied_prob",
    "implied_prob_sum",
    "n_runners",
]

TARGET_COL = "steamer"


def _split_by_time(df: pl.DataFrame, folds: int = 5) -> list[tuple[pl.DataFrame, pl.DataFrame]]:
    """Walk-forward splits. No shuffling -- time ordering preserved."""
    df = df.sort("market_off_time")
    n  = df.height
    step = n // (folds + 1)
    splits = []
    for i in range(1, folds + 1):
        train = df.slice(0, step * i)
        val   = df.slice(step * i, step)
        if train.is_empty() or val.is_empty():
            continue
        splits.append((train, val))
    return splits


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "auc":       float(roc_auc_score(y_true, y_pred)) if len(set(y_true)) > 1 else None,
        "avg_prec":  float(average_precision_score(y_true, y_pred)),
        "brier":     float(brier_score_loss(y_true, y_pred)),
        "base_rate": float(np.mean(y_true)),
        "n":         int(len(y_true)),
    }


def train() -> dict | None:
    if lgb is None:
        print("lightgbm not installed. `pip install lightgbm`.")
        return None

    ts_path = config.DATA_FEATURES / "training_set.parquet"
    if not ts_path.exists():
        print(f"No training set at {ts_path}. Run build_dataset.py first.")
        return None

    df = pl.read_parquet(ts_path)
    print(f"Loaded {df.height} rows, {df['market_id'].n_unique()} races")

    # Drop rows missing critical fields
    df = df.drop_nulls(subset=[TARGET_COL, "ltp", "market_off_time"])

    folds_report = []
    splits = _split_by_time(df, folds=5)
    booster = None

    for i, (train_df, val_df) in enumerate(splits, start=1):
        X_train = train_df.select(FEATURE_COLS).to_numpy()
        y_train = train_df[TARGET_COL].to_numpy()
        X_val   = val_df.select(FEATURE_COLS).to_numpy()
        y_val   = val_df[TARGET_COL].to_numpy()

        dtrain = lgb.Dataset(X_train, y_train, feature_name=FEATURE_COLS)
        dval   = lgb.Dataset(X_val,   y_val,   reference=dtrain)

        params = {
            "objective":       "binary",
            "metric":          "auc",
            "learning_rate":   0.03,
            "num_leaves":      63,
            "min_data_in_leaf":50,
            "feature_fraction":0.9,
            "bagging_fraction":0.9,
            "bagging_freq":    5,
            "verbose":        -1,
        }
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)],
        )

        pred = booster.predict(X_val)
        m = _metrics(y_val, pred)
        m["fold"] = i
        folds_report.append(m)
        print(f"  fold {i}: AUC={m['auc']:.4f}  AP={m['avg_prec']:.4f}  base={m['base_rate']:.3f}  n={m['n']}")

    # Baselines for comparison
    baselines = _compute_baselines(df)

    stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    if booster is not None:
        model_path = config.MODELS_DIR / f"steamer_lgbm_{stamp}.txt"
        booster.save_model(str(model_path))
        print(f"Saved model -> {model_path}")

    report = {
        "timestamp":   stamp,
        "n_rows":      df.height,
        "n_races":     df["market_id"].n_unique(),
        "folds":       folds_report,
        "baselines":   baselines,
        "feature_cols":FEATURE_COLS,
    }
    report_path = config.RESULTS_DIR / f"model_report_{stamp}.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Saved report -> {report_path}")

    return report


def _compute_baselines(df: pl.DataFrame) -> dict:
    """
    Null-hypothesis baselines. The trained model MUST beat these to matter.

    1. market_rank_inverse: predict P(steamer) = 1/(1+rank), favourites steam more
    2. biggest_shortener : predict P(steamer) = sigmoid(ltp_change_5m scaled)
    3. random            : Bernoulli at base rate
    """
    y = df[TARGET_COL].to_numpy()

    # Favourite-bias baseline
    rank = df["market_rank"].to_numpy().astype(float)
    fav_pred = 1.0 / (1.0 + rank)

    # Recent-shortener baseline
    chg = df["ltp_change_5m"].fill_null(0).to_numpy().astype(float)
    # Larger negative change = shortening = more likely steamer
    shortener_pred = 1.0 / (1.0 + np.exp(chg * 5))  # rough sigmoid

    # Random at base rate
    rand_pred = np.full_like(y, y.mean(), dtype=float)

    return {
        "favourite":  _metrics(y, fav_pred),
        "shortener":  _metrics(y, shortener_pred),
        "random":     _metrics(y, rand_pred),
    }


if __name__ == "__main__":
    train()
