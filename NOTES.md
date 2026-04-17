# Betfair Horse Racing — Order Book ML

**Goal:** Build an ML system that predicts steamers (horses whose price shortens significantly before the off) by reading order book dynamics on the Betfair Exchange, using tick-level historical data to train and live stream data to execute.

**Thesis:** Order book behaviour (placements, cancellations, imbalance, spoofing) leaks information about informed flow. Humans profit from this manually; AI should do it faster and across more markets simultaneously.

---

## Status

`active` — planning / pre-data-purchase phase.

## Why this vs forex

| Axis | Forex directional | Betfair racing order book |
|------|------------------|---------------------------|
| Data | OHLC candles (low info) | Full order book tick stream (high info) |
| Edge source | Predict macro price | Detect informed flow |
| Competition | Hedge funds, central banks | Pro syndicates (beatable) |
| Label quality | Noisy | Well-defined (steamer in N minutes) |
| Sample size | Slow (daily signals) | Fast (thousands of races/year) |
| Honest market | Yes but saturated | Yes — exchanges can't ban winners |

---

## Data

### Betfair Historic Data service
- Portal: `historicdata.betfair.com`
- Requires a Betfair account with some turnover
- Files: `.bz2` compressed JSON streams, same format as live API

### Tiers

| Tier | Content | Suitable? |
|------|---------|-----------|
| BASIC | 1-second snapshots of best 3 prices | No — misses placement/cancel events |
| ADVANCED | Tick-resolution best prices + matches | Maybe — for feature prototyping |
| **PRO** | **Full raw stream (identical to live)** | **Yes — this is what we need** |

### Budget
- 1 month UK+IRE PRO data: ~£40 (feasibility test)
- 12 months UK+IRE PRO data: ~£500-800 (full training set)
- Buy 1 month first. If the signal is visible, scale up.

---

## Architecture

```
Historical .bz2 ──┐
                  ├──► Parser ──► Parquet tick store (DuckDB)
Live Stream API ──┘                         │
                                            ▼
                              Feature engineering (Polars)
                                            │
                                            ▼
                            LightGBM steamer classifier
                                            │
                                            ▼
                      Paper trader ──► Live executor (guardrails)
```

---

## Tech stack

| Component | Choice | Reason |
|-----------|--------|--------|
| Language | Python | Betfair ecosystem |
| Parser | `betfairlightweight` | Only mature option for stream format |
| Storage | Parquet + DuckDB | Fast analytical queries, no server |
| Features | Polars | 5-10x faster than pandas on tick data |
| Model | LightGBM | Best tabular perf, fast inference |
| Execution | `betfairlightweight` | Same lib handles historical + live + betting |
| Hosting | Hetzner VPS (£5/mo) or London VPS (£15/mo) | Latency only matters for in-play |
| Dashboard | Streamlit | Reuse pattern from forex project |

---

## 4-week MVP plan

### Week 1 — Data pipeline
- Buy 1 month PRO data (UK horse racing) — ~£40
- Parse `.bz2` files into Parquet tick store
- Schema: `timestamp, market_id, selection_id, best_back, best_lay, ltp, traded_vol`
- Order events: `timestamp, market_id, selection_id, event_type, price, size`
- **Milestone:** Replay any race tick-by-tick.

### Week 2 — Features + labels
- **Steamer label:** price shortens ≥15% in final 5 min before off
- Features at T-30, T-15, T-10, T-5 minutes:
  - order book imbalance
  - cancellation rate
  - VWAP drift
  - large order count (>3x median size)
  - spread in ticks
  - price velocity
  - matched volume rate
- **Milestone:** Tabular dataset + binary label.

### Week 3 — Model + backtest
- LightGBM binary classifier
- Walk-forward validation (no shuffling)
- Evaluate AUC, calibration, EV after 5% commission + 2 ticks slippage
- **Baselines to beat:** always-back-favourite, always-back-biggest-shortener
- **Go / no-go gates:**
  - AUC > 0.60 + positive EV → continue
  - AUC < 0.55 → diagnose before proceeding

### Week 4 — Paper trading
- Live Betfair stream
- Model predicts in real time
- Paper trades logged to DB
- Go live only if paper matches backtest over 50+ races

---

## Pitfalls to avoid (lessons from forex project)

1. **Survivorship bias** — handle non-runners, voided markets, disconnects.
2. **Look-ahead leakage** — never use features whose value depends on future data.
3. **Assumed fills** — always model 1+ tick slippage. Backtest optimism kills live systems.
4. **Commission ratchet** — 5% base, worse with Premium Charge at volume. Model net, not gross.
5. **All-race training** — Class 6 Wolverhampton AW ≠ Royal Ascot. Segment or feature-engineer race context.
6. **No dumb baseline** — always run a null hypothesis in parallel. (Same discipline as forex baseline strategy.)

---

## Realistic expectations

- Starting bank: £1-2k
- Target: 5-15% monthly on turnover (not bankroll)
- Daily turnover: 20-50x bankroll once dialled in
- High variance — treat like a small business, not a get-rich-quick
- **Premium Charge ceiling** — up to 60% of profits taken from consistent winners above £250k lifetime profit. Not near-term, but eventual ceiling.

---

## Folder structure

```
betfair-racing/
├── NOTES.md                ← this file
├── data/
│   ├── raw/                ← downloaded .bz2 files (gitignored)
│   └── parsed/             ← Parquet tick store (gitignored)
├── src/
│   ├── parser.py           ← .bz2 → Parquet
│   ├── features.py         ← order book feature engineering
│   ├── model.py            ← LightGBM training + inference
│   ├── backtest.py         ← walk-forward eval
│   ├── paper_trader.py     ← live stream + paper P&L
│   └── live_trader.py      ← real execution (with guardrails)
├── notebooks/              ← exploratory analysis
└── models/                 ← saved LightGBM artifacts
```

---

## Immediate next steps

1. Confirm Betfair account is active + has some turnover (required for data portal access)
2. Buy 1 month of PRO UK horse racing data (~£40 feasibility test)
3. Install `betfairlightweight`, load one race, plot tick data
4. **Decision point:** does the order book visibly separate steamers from drifters to your eye?
   - Yes → commit to the 4-week MVP
   - No → walk away £40 wiser

---

*Last updated: 2026-04-17*
