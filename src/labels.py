"""
labels.py -- Generate training labels from parsed tick files.

Primary label: STEAMER
  A horse is labelled steamer=1 if its LTP shortens by at least
  STEAMER_THRESHOLD (default 15%) between the snapshot time and the off.

Also returns auxiliary labels useful for analysis:
    - final_ltp          price at the off
    - ltp_change_pct     (snapshot - final) / snapshot -- positive means steamer
    - final_rank         market rank at the off
    - winner             1 if this selection won the race (status == WINNER)
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from . import config


def _price_at(ticks: pl.DataFrame, ts: datetime) -> pl.DataFrame:
    return (
        ticks.filter(pl.col("timestamp") <= ts)
             .sort("timestamp")
             .group_by("selection_id")
             .last()
             .select(["selection_id", "ltp"])
    )


def build_labels_for_race(
    parquet_path: Path,
    market_off_time: datetime,
    snapshot_minutes: list[int] | None = None,
    steamer_threshold: float = config.STEAMER_THRESHOLD,
) -> pl.DataFrame:
    """
    Return one row per (selection, snapshot_minute) with labels.

    Steamer is defined relative to the final price at market_off_time.
    """
    if snapshot_minutes is None:
        snapshot_minutes = config.FEATURE_SNAPSHOTS_MIN

    ticks = pl.read_parquet(parquet_path)
    if ticks.is_empty():
        return pl.DataFrame()

    ticks = ticks.with_columns(
        pl.col("timestamp").cast(pl.Datetime(time_zone="UTC"))
    )

    final = _price_at(ticks, market_off_time).rename({"ltp": "final_ltp"})

    frames = []
    for m in snapshot_minutes:
        snap_ts = market_off_time - timedelta(minutes=m)
        snap = _price_at(ticks, snap_ts).rename({"ltp": "snapshot_ltp"})
        merged = snap.join(final, on="selection_id", how="inner")

        merged = merged.with_columns([
            pl.lit(m).alias("minutes_before_off"),
            ((pl.col("snapshot_ltp") - pl.col("final_ltp")) / pl.col("snapshot_ltp"))
              .alias("ltp_change_pct"),
        ])
        merged = merged.with_columns(
            (pl.col("ltp_change_pct") >= steamer_threshold).cast(pl.Int8).alias("steamer")
        )
        merged = merged.with_columns(
            pl.lit(str(parquet_path.stem)).alias("market_id")
        )
        frames.append(merged.select([
            "market_id", "selection_id", "minutes_before_off",
            "snapshot_ltp", "final_ltp", "ltp_change_pct", "steamer",
        ]))

    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")
