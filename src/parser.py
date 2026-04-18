"""
parser.py -- Convert Betfair historical .bz2 stream files to Parquet tick store.

Betfair historical PRO data comes as compressed JSON streams. Each file is
one market (one race) from market creation through settlement.

This parser extracts two tables per race:
  1. snapshots.parquet -- order book state at every tick
  2. events.parquet    -- every placement, cancellation, match

Usage:
    python parser.py --input data/raw/2026_04/ --output data/parsed/

Dependencies:
    pip install betfairlightweight polars pyarrow tqdm
"""

from __future__ import annotations

import argparse
import bz2
import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
from tqdm import tqdm


def iter_market_messages(path: Path):
    """Yield each JSON message from a Betfair stream file (.bz2 or plain)."""
    opener = bz2.open if path.suffix == ".bz2" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # Skip malformed lines rather than blow up the whole file
                continue


def parse_market_file(path: Path) -> tuple[pl.DataFrame | None, dict]:
    """
    Parse one Betfair stream file into a snapshot DataFrame.

    Returns (snapshots_df, market_metadata).
    snapshots_df has one row per (timestamp, selection_id).

    This is intentionally MVP-simple. It captures best back/lay + LTP at each
    publish time. Full order book depth + order events come in a later pass.
    """
    rows = []
    market_meta = {}
    market_id = None

    for msg in iter_market_messages(path):
        if msg.get("op") != "mcm":
            continue

        publish_time_ms = msg.get("pt")
        if publish_time_ms is None:
            continue
        ts = datetime.fromtimestamp(publish_time_ms / 1000, tz=timezone.utc)

        for mc in msg.get("mc", []):
            if market_id is None:
                market_id = mc.get("id")

            # Market definition gives us race metadata (runners, start time, etc.)
            md = mc.get("marketDefinition")
            if md is not None:
                market_meta.update({
                    "market_id": market_id,
                    "event_name": md.get("eventName"),
                    "market_time": md.get("marketTime"),
                    "venue": md.get("venue"),
                    "country_code": md.get("countryCode"),
                    "number_of_runners": md.get("numberOfActiveRunners"),
                    "status": md.get("status"),
                    "in_play": md.get("inPlay"),
                })

            # Runner changes -- order book updates per horse
            for rc in mc.get("rc", []):
                selection_id = rc.get("id")
                ltp = rc.get("ltp")
                tv = rc.get("tv")  # total matched volume for this runner

                # Best back / lay prices (atb = available to back, atl = to lay)
                best_back_price = None
                best_back_size = None
                best_lay_price = None
                best_lay_size = None

                if rc.get("batb"):
                    # batb: [[level, price, size], ...] level 0 = best
                    top = sorted(rc["batb"], key=lambda x: x[0])[0]
                    best_back_price, best_back_size = top[1], top[2]

                if rc.get("batl"):
                    top = sorted(rc["batl"], key=lambda x: x[0])[0]
                    best_lay_price, best_lay_size = top[1], top[2]

                rows.append({
                    "timestamp":        ts,
                    "market_id":        market_id,
                    "selection_id":     selection_id,
                    "ltp":              ltp,
                    "traded_volume":    tv,
                    "best_back_price":  best_back_price,
                    "best_back_size":   best_back_size,
                    "best_lay_price":   best_lay_price,
                    "best_lay_size":    best_lay_size,
                })

    if not rows:
        return None, market_meta

    df = pl.DataFrame(rows)
    return df, market_meta


def parse_directory(input_dir: Path, output_dir: Path) -> None:
    """Walk input_dir for .bz2 files and write one parquet per race to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Betfair market files are named "1.<market_id>.bz2". Event-level metadata
    # files in the archive are named "<event_id>.bz2" (no leading "1.") and
    # don't contain tick data -- skip them.
    all_bz2 = sorted(input_dir.rglob("*.bz2"))
    files   = [p for p in all_bz2 if p.name.startswith("1.")]
    skipped = len(all_bz2) - len(files)
    if not files:
        print(f"No market .bz2 files (1.*.bz2) found under {input_dir}")
        return
    print(f"Found {len(files)} market files (skipping {skipped} non-market files)")

    manifest_rows = []

    for path in tqdm(files, desc="parsing races"):
        try:
            df, meta = parse_market_file(path)
        except Exception as exc:
            print(f"  [skip] {path.name}: {exc}")
            continue

        if df is None or df.is_empty():
            continue

        out_path = output_dir / f"{meta.get('market_id', path.stem)}.parquet"
        df.write_parquet(out_path)

        manifest_rows.append({
            "source_file":  str(path),
            "parquet_file": str(out_path),
            "rows":         df.height,
            **meta,
        })

    if manifest_rows:
        manifest = pl.DataFrame(manifest_rows)
        manifest.write_parquet(output_dir / "_manifest.parquet")
        print(f"\nParsed {len(manifest_rows)} races -> {output_dir}")
        print(f"Manifest: {output_dir / '_manifest.parquet'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse Betfair historical .bz2 files to Parquet")
    ap.add_argument("--input",  required=True, type=Path, help="Directory of .bz2 files")
    ap.add_argument("--output", required=True, type=Path, help="Output Parquet directory")
    args = ap.parse_args()

    parse_directory(args.input, args.output)


if __name__ == "__main__":
    main()
