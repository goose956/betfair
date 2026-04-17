"""
paper_trader.py -- Listen to live stream, run the model, log simulated bets.

No real money is placed. Each time the model fires above threshold, we:
  1. Record the best back price at that moment (simulated entry)
  2. Wait for the off and record the final LTP (simulated exit)
  3. Log P/L to a SQLite DB for later comparison vs backtest

Usage:
    python -m src.paper_trader --model models/steamer_lgbm_YYYY.txt

Design note:
  We reuse the *same* feature functions the backtest uses, so paper and
  backtest produce identical outputs on identical data. If paper diverges
  from backtest in live conditions, that gap IS the live slippage reality.
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

from . import config


log = logging.getLogger("paper")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


DB_PATH = config.RESULTS_DIR / "paper_trades.db"


SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_bets (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    fired_at         TEXT    NOT NULL,
    market_id        TEXT    NOT NULL,
    selection_id     INTEGER NOT NULL,
    minutes_before_off INTEGER,
    p_steamer        REAL,
    entry_price      REAL,
    exit_price       REAL,
    stake            REAL,
    gross_pl         REAL,
    net_pl           REAL,
    settled          INTEGER DEFAULT 0,
    settled_at       TEXT
);
"""


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    return conn


def record_fire(market_id: str, selection_id: int, minutes_before_off: int,
                p_steamer: float, entry_price: float) -> int:
    conn = _db()
    cur = conn.execute(
        """INSERT INTO paper_bets
           (fired_at, market_id, selection_id, minutes_before_off,
            p_steamer, entry_price, stake)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            datetime.now(timezone.utc).isoformat(),
            market_id, selection_id, minutes_before_off,
            p_steamer, entry_price, config.STAKE_PER_BET,
        ),
    )
    conn.commit()
    bet_id = cur.lastrowid
    conn.close()
    log.info("Paper bet #%s logged: market=%s sel=%s @%s p=%.3f",
             bet_id, market_id, selection_id, entry_price, p_steamer)
    return bet_id


def settle_bet(bet_id: int, exit_price: float) -> None:
    conn = _db()
    row = conn.execute(
        "SELECT entry_price, stake FROM paper_bets WHERE id=?", (bet_id,)
    ).fetchone()
    if not row:
        conn.close()
        return
    entry, stake = row
    if exit_price is None or exit_price <= 1.01:
        conn.close()
        return
    gross = stake * (entry / exit_price - 1.0)
    net   = gross * (1 - config.COMMISSION_RATE) if gross > 0 else gross
    conn.execute(
        """UPDATE paper_bets
           SET exit_price=?, gross_pl=?, net_pl=?, settled=1, settled_at=?
           WHERE id=?""",
        (exit_price, gross, net,
         datetime.now(timezone.utc).isoformat(), bet_id),
    )
    conn.commit()
    conn.close()
    log.info("Paper bet #%s settled: exit=%s net=%.3f", bet_id, exit_price, net)


# ---------------------------------------------------------------------------
# Live loop skeleton -- integration with live_recorder listener comes later.
# Keeping this as a stub so the DB + schema exist and can be tested without
# a live connection.
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    args = ap.parse_args()

    if lgb is None:
        print("lightgbm not installed.")
        return
    if not args.model.exists():
        print(f"Model not found: {args.model}")
        return

    # Just initialise the DB for now -- live integration added in next phase.
    _db().close()
    log.info("Paper trader initialised. DB at %s", DB_PATH)
    log.info("Live integration: wire this into live_recorder.FileWriterListener "
             "and call record_fire/settle_bet from the stream handler.")


if __name__ == "__main__":
    main()
