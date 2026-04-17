"""
features.py -- Build per-horse feature snapshots from a parsed tick file.

Input:  Parquet file produced by parser.py (one file per race).
Output: A DataFrame with one row per (selection_id, snapshot_minute_before_off).

Features are computed from a rolling window ending at the snapshot time,
so they use only information available at the prediction moment (no leakage).

Feature list (starting point -- expand iteratively):
    - ltp                        last traded price at snapshot
    - ltp_change_5m              price change over prior 5 min
    - ltp_change_15m             price change over prior 15 min
    - ltp_velocity               d(ltp)/dt over last 2 min
    - spread_ticks               best_lay - best_back in Betfair ticks
    - order_book_imbalance       (back_size - lay_size)/(back_size + lay_size)
    - back_size                  top-of-book back size
    - lay_size                   top-of-book lay size
    - traded_volume              cumulative matched on this runner
    - traded_volume_rate_2m      GBP matched per minute over last 2 min
    - market_rank                runner's rank by LTP (1 = favourite)
    - implied_prob               1 / ltp
    - implied_prob_sum           sum across runners (market overround proxy)
    - n_runners                  active runners at snapshot
    - seconds_to_off             how far from off we are
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from . import config


# ---------------------------------------------------------------------------
# Betfair price ladder -- used to compute spread in ticks
# ---------------------------------------------------------------------------

def _build_price_ladder() -> list[float]:
    """Betfair's discrete price ladder. 1.01 -> 1000 in variable tick sizes."""
    ladder: list[float] = []
    ranges = [
        (1.01, 2.00,  0.01),
        (2.00, 3.00,  0.02),
        (3.00, 4.00,  0.05),
        (4.00, 6.00,  0.10),
        (6.00, 10.0,  0.20),
        (10.0, 20.0,  0.50),
        (20.0, 30.0,  1.00),
        (30.0, 50.0,  2.00),
        (50.0, 100.0, 5.00),
        (100.0, 1000.0, 10.0),
    ]
    for lo, hi, step in ranges:
        p = lo
        while p < hi - 1e-9:
            ladder.append(round(p, 2))
            p += step
    ladder.append(1000.0)
    return ladder


PRICE_LADDER = _build_price_ladder()
_LADDER_INDEX = {p: i for i, p in enumerate(PRICE_LADDER)}


def ticks_between(low: float | None, high: float | None) -> int | None:
    """Return the number of Betfair ticks between two prices."""
    if low is None or high is None:
        return None
    # Snap to nearest ladder entry
    def _snap(p: float) -> int:
        best = min(_LADDER_INDEX.keys(), key=lambda x: abs(x - p))
        return _LADDER_INDEX[best]
    return _snap(high) - _snap(low)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _as_of(df: pl.DataFrame, ts: datetime) -> pl.DataFrame:
    """Return the most-recent row per selection with timestamp <= ts."""
    return (
        df.filter(pl.col("timestamp") <= ts)
          .sort("timestamp")
          .group_by("selection_id")
          .last()
    )


def compute_snapshot_features(
    ticks: pl.DataFrame,
    market_off_time: datetime,
    minutes_before_off: int,
) -> pl.DataFrame:
    """
    Compute one row of features per selection for a given snapshot minute.
    """
    snapshot_ts = market_off_time - timedelta(minutes=minutes_before_off)
    window_2m   = snapshot_ts - timedelta(minutes=2)
    window_5m   = snapshot_ts - timedelta(minutes=5)
    window_15m  = snapshot_ts - timedelta(minutes=15)

    now_df     = _as_of(ticks, snapshot_ts)
    past_2m    = _as_of(ticks, window_2m)
    past_5m    = _as_of(ticks, window_5m)
    past_15m   = _as_of(ticks, window_15m)

    # Join past prices to current snapshot
    out = now_df.select([
        "selection_id", "ltp", "traded_volume",
        "best_back_price", "best_back_size",
        "best_lay_price",  "best_lay_size",
    ]).rename({
        "best_back_price": "back_price",
        "best_back_size":  "back_size",
        "best_lay_price":  "lay_price",
        "best_lay_size":   "lay_size",
    })

    for label, past in [("2m", past_2m), ("5m", past_5m), ("15m", past_15m)]:
        out = out.join(
            past.select(["selection_id", "ltp", "traded_volume"])
                .rename({"ltp": f"ltp_{label}", "traded_volume": f"tv_{label}"}),
            on="selection_id",
            how="left",
        )

    # Derived features
    out = out.with_columns([
        (pl.col("ltp") - pl.col("ltp_5m")).alias("ltp_change_5m"),
        (pl.col("ltp") - pl.col("ltp_15m")).alias("ltp_change_15m"),
        ((pl.col("ltp") - pl.col("ltp_2m")) / 2.0).alias("ltp_velocity_per_min"),
        (pl.col("traded_volume") - pl.col("tv_2m")).alias("tv_2m_delta"),
        ((pl.col("traded_volume") - pl.col("tv_2m")) / 2.0).alias("tv_rate_per_min_2m"),
        (pl.col("lay_price") - pl.col("back_price")).alias("spread_price"),
        ((pl.col("back_size") - pl.col("lay_size"))
         / (pl.col("back_size") + pl.col("lay_size") + 1e-9)
        ).alias("order_book_imbalance"),
        (1.0 / pl.col("ltp")).alias("implied_prob"),
        pl.lit(minutes_before_off).alias("minutes_before_off"),
    ])

    # Market-level features
    n_runners = out.height
    out = out.with_columns([
        pl.col("ltp").rank(method="ordinal").alias("market_rank"),
        pl.lit(n_runners).alias("n_runners"),
        pl.col("implied_prob").sum().alias("implied_prob_sum"),
    ])

    # Spread in ticks -- computed row-wise (ladder not vectorisable)
    spread_ticks = []
    for row in out.iter_rows(named=True):
        spread_ticks.append(ticks_between(row["back_price"], row["lay_price"]))
    out = out.with_columns(pl.Series("spread_ticks", spread_ticks))

    return out


def build_features_for_race(
    parquet_path: Path,
    market_off_time: datetime,
    snapshot_minutes: list[int] | None = None,
) -> pl.DataFrame:
    """Build features for a single race across all configured snapshot times."""
    if snapshot_minutes is None:
        snapshot_minutes = config.FEATURE_SNAPSHOTS_MIN

    ticks = pl.read_parquet(parquet_path)
    if ticks.is_empty():
        return pl.DataFrame()

    ticks = ticks.with_columns(
        pl.col("timestamp").cast(pl.Datetime(time_zone="UTC"))
    )

    frames = []
    for m in snapshot_minutes:
        try:
            snap = compute_snapshot_features(ticks, market_off_time, m)
            if not snap.is_empty():
                snap = snap.with_columns(pl.lit(str(parquet_path.stem)).alias("market_id"))
                frames.append(snap)
        except Exception as exc:
            print(f"  [warn] snapshot {m}min failed for {parquet_path.name}: {exc}")

    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")
