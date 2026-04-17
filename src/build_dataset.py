"""
build_dataset.py -- Walk the parsed races, join features + labels, save training set.

Usage:
    python -m src.build_dataset

Reads:
    data/parsed/_manifest.parquet  (written by parser.py)
    data/parsed/<market_id>.parquet

Writes:
    data/features/training_set.parquet
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import polars as pl
from tqdm import tqdm

from . import config
from .features import build_features_for_race
from .labels   import build_labels_for_race


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        # Betfair format: "2026-04-17T14:05:00.000Z"
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def build() -> Path | None:
    manifest_path = config.DATA_PARSED / "_manifest.parquet"
    if not manifest_path.exists():
        print(f"No manifest at {manifest_path}. Run parser.py first.")
        return None

    manifest = pl.read_parquet(manifest_path)
    print(f"Manifest has {manifest.height} races")

    all_rows = []
    skipped  = 0

    for row in tqdm(manifest.iter_rows(named=True), total=manifest.height, desc="building"):
        mkt_time = _parse_iso(row.get("market_time"))
        if mkt_time is None:
            skipped += 1
            continue

        parquet_file = Path(row["parquet_file"])
        if not parquet_file.exists():
            skipped += 1
            continue

        try:
            feats  = build_features_for_race(parquet_file, mkt_time)
            labels = build_labels_for_race(parquet_file, mkt_time)
        except Exception as exc:
            print(f"  [skip] {parquet_file.name}: {exc}")
            skipped += 1
            continue

        if feats.is_empty() or labels.is_empty():
            skipped += 1
            continue

        joined = feats.join(
            labels,
            on=["market_id", "selection_id", "minutes_before_off"],
            how="inner",
        )
        if joined.is_empty():
            skipped += 1
            continue

        joined = joined.with_columns([
            pl.lit(row.get("venue")).alias("venue"),
            pl.lit(row.get("country_code")).alias("country_code"),
            pl.lit(mkt_time).alias("market_off_time"),
        ])
        all_rows.append(joined)

    if not all_rows:
        print("No rows built. Check that parsed data matches manifest.")
        return None

    combined = pl.concat(all_rows, how="diagonal_relaxed")
    out_path = config.DATA_FEATURES / "training_set.parquet"
    combined.write_parquet(out_path)

    print(f"\nWrote {combined.height} rows to {out_path}")
    print(f"Skipped {skipped} races")
    print(f"\nClass balance (steamer=1): {combined['steamer'].mean():.3f}")
    return out_path


if __name__ == "__main__":
    build()
