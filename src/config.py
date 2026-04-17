"""
config.py -- Central configuration.

Credentials come from environment variables or a local .env file (never commit).
Everything else is a plain module-level constant you can tweak.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
DATA_RAW      = PROJECT_ROOT / "data" / "raw"
DATA_PARSED   = PROJECT_ROOT / "data" / "parsed"
DATA_FEATURES = PROJECT_ROOT / "data" / "features"
MODELS_DIR    = PROJECT_ROOT / "models"
RESULTS_DIR   = PROJECT_ROOT / "results"
LOGS_DIR      = PROJECT_ROOT / "logs"

for d in (DATA_RAW, DATA_PARSED, DATA_FEATURES, MODELS_DIR, RESULTS_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Optional .env loader (no python-dotenv dependency)
# ---------------------------------------------------------------------------

def _load_env_file() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_env_file()


# ---------------------------------------------------------------------------
# Betfair credentials (set via .env, never commit)
# ---------------------------------------------------------------------------

BETFAIR_USERNAME = os.environ.get("BETFAIR_USERNAME", "")
BETFAIR_PASSWORD = os.environ.get("BETFAIR_PASSWORD", "")
BETFAIR_APP_KEY  = os.environ.get("BETFAIR_APP_KEY",  "")
BETFAIR_CERT     = os.environ.get("BETFAIR_CERT",     "")  # path to .crt if using non-interactive login
BETFAIR_CERT_KEY = os.environ.get("BETFAIR_CERT_KEY", "")  # path to .key

def have_credentials() -> bool:
    return bool(BETFAIR_USERNAME and BETFAIR_PASSWORD and BETFAIR_APP_KEY)


# ---------------------------------------------------------------------------
# Strategy / model settings
# ---------------------------------------------------------------------------

# Markets we care about
COUNTRY_CODES    = ["GB", "IE"]
MARKET_TYPES     = ["WIN"]
EVENT_TYPE_IDS   = ["7"]  # 7 = Horse Racing on Betfair

# Steamer label
STEAMER_THRESHOLD    = 0.15    # price shortens by >=15% in window
STEAMER_WINDOW_MIN   = 5       # final N minutes before off

# Feature snapshot times (minutes before off)
FEATURE_SNAPSHOTS_MIN = [30, 15, 10, 5, 2]

# Position sizing / guardrails
STAKE_PER_BET         = 5.0     # GBP, initial conservative size
MAX_DAILY_EXPOSURE    = 100.0   # GBP, kill switch trips above this
MAX_DAILY_LOSS        = 50.0    # GBP, kill switch trips below this
COMMISSION_RATE       = 0.05    # 5% Betfair base
MIN_MODEL_CONFIDENCE  = 0.65    # only fire bets above this probability

# Files live_trader watches -- creating `kill.flag` halts within 1 second
KILL_FILE             = PROJECT_ROOT / "kill.flag"
