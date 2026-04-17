"""
backtest.py -- Simulate a betting strategy on historical predictions.

Strategy under test (simple starter):
    At the earliest snapshot where model P(steamer) >= MIN_MODEL_CONFIDENCE:
      BACK the horse at best available back price
      Assume we get matched at one tick worse (conservative slippage)
      TRADE OUT at the final (off) price
      P/L = (entry_price / exit_price - 1) * stake  [for a back bet traded out]

Costs:
    - 2 ticks slippage on entry
    - COMMISSION_RATE on any net positive P/L per market

Usage:
    python -m src.backtest --model models/steamer_lgbm_YYYY.txt
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy  as np
import polars as pl

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

from . import config
from .model    import FEATURE_COLS
from .features import PRICE_LADDER, _LADDER_INDEX


def _tick_shift(price: float | None, ticks: int) -> float | None:
    if price is None:
        return None
    nearest = min(_LADDER_INDEX.keys(), key=lambda x: abs(x - price))
    idx = _LADDER_INDEX[nearest] + ticks
    idx = max(0, min(idx, len(PRICE_LADDER) - 1))
    return PRICE_LADDER[idx]


def run_backtest(
    model_path: Path,
    min_confidence: float = config.MIN_MODEL_CONFIDENCE,
    stake: float = config.STAKE_PER_BET,
    slippage_ticks: int = 2,
    commission: float = config.COMMISSION_RATE,
) -> dict | None:
    if lgb is None:
        print("lightgbm not installed.")
        return None

    ts_path = config.DATA_FEATURES / "training_set.parquet"
    if not ts_path.exists():
        print(f"No training set at {ts_path}.")
        return None

    df = pl.read_parquet(ts_path).sort(["market_id", "minutes_before_off"], descending=[False, True])
    booster = lgb.Booster(model_file=str(model_path))

    X = df.select(FEATURE_COLS).to_numpy()
    df = df.with_columns(pl.Series("p_steamer", booster.predict(X)))

    # Pick earliest snapshot per (market, selection) where model fires
    fires = (
        df.filter(pl.col("p_steamer") >= min_confidence)
          .sort(["market_id", "selection_id", "minutes_before_off"], descending=[False, False, True])
          .group_by(["market_id", "selection_id"])
          .first()
    )

    if fires.is_empty():
        print("Model never fired above threshold. Lower confidence or retrain.")
        return None

    bets = []
    for row in fires.iter_rows(named=True):
        entry_price = row["back_price"]
        exit_price  = row["final_ltp"]
        if entry_price is None or exit_price is None or exit_price <= 1.01:
            continue

        # Conservative fill: 2 ticks worse on entry
        filled_entry = _tick_shift(entry_price, -slippage_ticks)
        if filled_entry is None or filled_entry <= 1.01:
            continue

        # Back bet traded out: P/L = stake * (filled_entry / exit_price - 1)
        gross_pl = stake * (filled_entry / exit_price - 1.0)
        net_pl   = gross_pl * (1 - commission) if gross_pl > 0 else gross_pl

        bets.append({
            "market_id":    row["market_id"],
            "selection_id": row["selection_id"],
            "minutes_before_off": row["minutes_before_off"],
            "p_steamer":    row["p_steamer"],
            "entry_price":  filled_entry,
            "exit_price":   exit_price,
            "gross_pl":     gross_pl,
            "net_pl":       net_pl,
            "steamer":      row["steamer"],
        })

    if not bets:
        print("No valid bets after filtering.")
        return None

    bets_df = pl.DataFrame(bets)
    total_pl    = float(bets_df["net_pl"].sum())
    total_staked = stake * bets_df.height
    hit_rate    = float(bets_df["steamer"].mean())
    roi         = total_pl / total_staked if total_staked else 0.0

    summary = {
        "model":        str(model_path),
        "n_bets":       bets_df.height,
        "n_markets":    bets_df["market_id"].n_unique(),
        "total_staked": total_staked,
        "total_pl":     total_pl,
        "roi_pct":      roi * 100,
        "hit_rate":     hit_rate,
        "avg_p_model":  float(bets_df["p_steamer"].mean()),
        "min_confidence": min_confidence,
        "stake":        stake,
        "slippage_ticks": slippage_ticks,
        "commission":   commission,
    }

    print(json.dumps(summary, indent=2))

    stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    bets_df.write_parquet(config.RESULTS_DIR / f"backtest_bets_{stamp}.parquet")
    (config.RESULTS_DIR / f"backtest_summary_{stamp}.json").write_text(
        json.dumps(summary, indent=2)
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--confidence", type=float, default=config.MIN_MODEL_CONFIDENCE)
    ap.add_argument("--stake", type=float, default=config.STAKE_PER_BET)
    args = ap.parse_args()
    run_backtest(args.model, min_confidence=args.confidence, stake=args.stake)


if __name__ == "__main__":
    main()
