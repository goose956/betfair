"""
live_recorder.py -- Subscribe to Betfair live stream and save messages to disk.

Purpose: build our own tick-level training set for free by recording live,
in the exact same format as Betfair historical PRO data. This means the
parser written for historical data works on our recordings with no changes.

Usage:
    python -m src.live_recorder

Requires credentials in .env (see .env.example).
"""

from __future__ import annotations

import bz2
import json
import logging
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import betfairlightweight
    from betfairlightweight.streaming.listener import BaseListener
except ImportError:
    betfairlightweight = None
    BaseListener = object  # placeholder so module still imports

from . import config


log = logging.getLogger("recorder")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


class FileWriterListener(BaseListener):
    """Writes each raw stream message to a per-day bz2 file."""

    def __init__(self, output_dir: Path) -> None:
        super().__init__()
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._current_path: Path | None = None
        self._current_fh = None
        self._current_day: str | None = None

    def _rotate_if_needed(self) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self._current_day:
            if self._current_fh is not None:
                self._current_fh.close()
            self._current_day  = today
            self._current_path = self.output_dir / f"stream_{today}.jsonl.bz2"
            self._current_fh   = bz2.open(self._current_path, "at", encoding="utf-8")
            log.info("Rotating output -> %s", self._current_path)

    def on_data(self, raw_data: str) -> None:  # pragma: no cover -- live only
        self._rotate_if_needed()
        if self._current_fh is not None:
            self._current_fh.write(raw_data.rstrip() + "\n")
            self._current_fh.flush()


def build_market_filter():
    import betfairlightweight.filters as f  # noqa
    return f.streaming_market_filter(
        event_type_ids=config.EVENT_TYPE_IDS,
        country_codes=config.COUNTRY_CODES,
        market_types=config.MARKET_TYPES,
    )


def build_data_filter():
    import betfairlightweight.filters as f
    # EX_ALL_OFFERS gives full order book. EX_MARKET_DEF gives metadata.
    return f.streaming_market_data_filter(
        fields=[
            "EX_ALL_OFFERS",
            "EX_TRADED_VOL",
            "EX_LTP",
            "EX_MARKET_DEF",
        ],
        ladder_levels=3,
    )


def run() -> None:
    if betfairlightweight is None:
        print("betfairlightweight not installed. `pip install betfairlightweight`.")
        return
    if not config.have_credentials():
        print("Missing credentials. Fill in .env from .env.example.")
        return

    client = betfairlightweight.APIClient(
        username=config.BETFAIR_USERNAME,
        password=config.BETFAIR_PASSWORD,
        app_key=config.BETFAIR_APP_KEY,
        certs=config.BETFAIR_CERT or None,
    )

    # Try cert-based login first (non-interactive), fall back to interactive.
    try:
        if config.BETFAIR_CERT and config.BETFAIR_CERT_KEY:
            client.login()
        else:
            client.login_interactive()
    except Exception as exc:
        log.exception("Login failed: %s", exc)
        return

    log.info("Logged in to Betfair")

    listener = FileWriterListener(output_dir=config.DATA_RAW / "live")
    stream = client.streaming.create_stream(listener=listener)
    stream.subscribe_to_markets(
        market_filter=build_market_filter(),
        market_data_filter=build_data_filter(),
    )

    def _shutdown(signum, frame):  # noqa
        log.info("Shutdown signal received, closing stream")
        try:
            stream.stop()
        finally:
            client.logout()
        sys.exit(0)

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    log.info("Recording... press Ctrl-C to stop")
    try:
        stream.start()
    except Exception as exc:
        log.exception("Stream crashed: %s", exc)
        time.sleep(5)


if __name__ == "__main__":
    run()
