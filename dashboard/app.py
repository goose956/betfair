"""
dashboard/app.py -- Streamlit dashboard for the Betfair racing project.

Run with:
    streamlit run dashboard/app.py

Pages:
    - Overview: system status, data + model counts, last paper P/L
    - Training set: class balance, feature distributions
    - Model results: fold metrics, baseline comparison
    - Backtest: bet log, ROI curve
    - Paper trades: live paper bets, settlement status
    - Kill switch: big red button that writes config.KILL_FILE
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

# Make src importable when Streamlit launches from project root
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402


st.set_page_config(page_title="Betfair Racing ML", layout="wide")
st.sidebar.title("Betfair Racing ML")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Training set", "Model results", "Backtest", "Paper trades", "Kill switch"],
)


def _latest(glob: str, root: Path) -> Path | None:
    files = sorted(root.glob(glob))
    return files[-1] if files else None


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------

if page == "Overview":
    st.title("System overview")

    c1, c2, c3, c4 = st.columns(4)

    raw_files     = list((config.DATA_RAW).rglob("*.bz2"))
    parsed_files  = list((config.DATA_PARSED).glob("*.parquet"))
    model_files   = list((config.MODELS_DIR).glob("*.txt"))
    has_trainset  = (config.DATA_FEATURES / "training_set.parquet").exists()

    c1.metric("Raw .bz2 files",    len(raw_files))
    c2.metric("Parsed races",      max(0, len(parsed_files) - 1))  # minus manifest
    c3.metric("Trained models",    len(model_files))
    c4.metric("Training set?",     "Yes" if has_trainset else "No")

    st.divider()

    st.subheader("Credentials")
    st.write("Betfair credentials present:" ,
             "Yes" if config.have_credentials() else "No (paper/backtest still work)")

    st.subheader("Kill switch")
    st.write(f"Kill file: `{config.KILL_FILE}` — exists: {config.KILL_FILE.exists()}")


# ---------------------------------------------------------------------------
# Training set
# ---------------------------------------------------------------------------

elif page == "Training set":
    st.title("Training set")
    ts_path = config.DATA_FEATURES / "training_set.parquet"
    if not ts_path.exists():
        st.info("No training set yet. Run `python -m src.build_dataset`.")
    else:
        df = pd.read_parquet(ts_path)
        st.write(f"**Rows:** {len(df):,} | **Races:** {df['market_id'].nunique():,}")
        st.write(f"**Steamer rate:** {df['steamer'].mean():.3f}")

        st.subheader("Class balance by snapshot")
        by_snap = df.groupby("minutes_before_off")["steamer"].agg(["mean", "count"])
        st.dataframe(by_snap)

        st.subheader("Feature summary")
        st.dataframe(df.describe())


# ---------------------------------------------------------------------------
# Model results
# ---------------------------------------------------------------------------

elif page == "Model results":
    st.title("Model results")
    latest = _latest("model_report_*.json", config.RESULTS_DIR)
    if not latest:
        st.info("No model report yet. Run `python -m src.model`.")
    else:
        report = json.loads(latest.read_text())
        st.write(f"Report: `{latest.name}`")
        st.write(f"**Rows:** {report['n_rows']:,} | **Races:** {report['n_races']:,}")

        st.subheader("Fold metrics")
        folds_df = pd.DataFrame(report["folds"])
        st.dataframe(folds_df)

        st.subheader("Baselines (model must beat these)")
        baselines_df = pd.DataFrame(report["baselines"]).T
        st.dataframe(baselines_df)


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

elif page == "Backtest":
    st.title("Backtest")
    latest_summary = _latest("backtest_summary_*.json", config.RESULTS_DIR)
    latest_bets    = _latest("backtest_bets_*.parquet", config.RESULTS_DIR)

    if not latest_summary:
        st.info("No backtest yet. Run `python -m src.backtest --model <model_path>`.")
    else:
        summary = json.loads(latest_summary.read_text())
        c1, c2, c3 = st.columns(3)
        c1.metric("Bets",   summary["n_bets"])
        c2.metric("ROI %",  f"{summary['roi_pct']:.2f}")
        c3.metric("Hit rate", f"{summary['hit_rate']:.3f}")

        st.json(summary)

        if latest_bets:
            bets = pd.read_parquet(latest_bets)
            bets = bets.sort_values("market_id")
            bets["cum_pl"] = bets["net_pl"].cumsum()
            st.subheader("Cumulative P/L")
            st.line_chart(bets["cum_pl"])
            st.dataframe(bets.tail(50))


# ---------------------------------------------------------------------------
# Paper trades
# ---------------------------------------------------------------------------

elif page == "Paper trades":
    st.title("Paper trades")
    db_path = config.RESULTS_DIR / "paper_trades.db"
    if not db_path.exists():
        st.info("No paper trades DB yet. Run `python -m src.paper_trader --model <model>` "
                "to initialise, then hook into live_recorder.")
    else:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql("SELECT * FROM paper_bets ORDER BY id DESC", conn)
        conn.close()
        if df.empty:
            st.write("DB exists but no bets logged yet.")
        else:
            settled = df[df["settled"] == 1]
            c1, c2, c3 = st.columns(3)
            c1.metric("Total bets",   len(df))
            c2.metric("Settled",      len(settled))
            c3.metric("Net P/L (£)",  f"{settled['net_pl'].sum():.2f}")
            st.dataframe(df.head(200))


# ---------------------------------------------------------------------------
# Kill switch
# ---------------------------------------------------------------------------

elif page == "Kill switch":
    st.title("Kill switch")
    st.write(f"Kill file: `{config.KILL_FILE}`")
    exists = config.KILL_FILE.exists()
    st.write(f"Currently set: **{exists}**")

    if exists:
        if st.button("Clear kill file (resume trading)"):
            config.KILL_FILE.unlink()
            st.success("Kill file cleared. Bot will resume on next cycle.")
            st.rerun()
    else:
        if st.button("HALT ALL TRADING", type="primary"):
            config.KILL_FILE.write_text("killed via dashboard")
            st.error("Kill file written. Bot will halt within 1 second.")
            st.rerun()
