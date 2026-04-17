# Betfair Racing ML

Order-book machine learning on Betfair Exchange UK/IRE horse racing. Detects steamers (horses whose price shortens significantly before the off) from tick-level market microstructure.

See `NOTES.md` for the full project thesis, budget, and 4-week plan.

---

## Quick start

### 1. Install

```bash
cd projects/betfair-racing
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Get some data (choose one)

**Option A — free sample files:** download Betfair's free samples from
https://historicdata.betfair.com and drop the `.bz2` files into `data/raw/`.

**Option B — record live (also free):** copy `.env.example` to `.env`,
fill in your Betfair credentials, and run:

```bash
python -m src.live_recorder
```

Files land in `data/raw/live/stream_<date>.jsonl.bz2`.

**Option C — paid historical (fastest):** buy 1 month of PRO UK racing
from https://historicdata.betfair.com (~£40). Drop files into `data/raw/`.

### 3. Parse raw files → Parquet tick store

```bash
python src/parser.py --input data/raw --output data/parsed
```

### 4. Build training set (features + labels)

```bash
python -m src.build_dataset
```

### 5. Train the model

```bash
python -m src.model
```

Prints per-fold AUC, baseline comparison, and writes `models/steamer_lgbm_*.txt`.

### 6. Backtest

```bash
python -m src.backtest --model models/steamer_lgbm_<stamp>.txt
```

### 7. Dashboard

```bash
streamlit run dashboard/app.py
```

---

## Module map

| Module | Purpose |
|--------|---------|
| `src/config.py` | Paths, credentials, strategy knobs |
| `src/parser.py` | `.bz2` stream → Parquet tick store |
| `src/features.py` | Order book features at snapshot times |
| `src/labels.py` | Steamer labels from final price |
| `src/build_dataset.py` | Walk manifest, join features + labels |
| `src/model.py` | LightGBM training + walk-forward validation + baselines |
| `src/backtest.py` | Simulated bets with slippage + commission |
| `src/live_recorder.py` | Subscribe to live stream, record to `.bz2` |
| `src/paper_trader.py` | Log simulated bets from live model fires |
| `dashboard/app.py` | Streamlit dashboard + kill switch |

---

## Go / no-go gates

| Stage | Gate | Action if fail |
|-------|------|----------------|
| After Week 2 | Do feature distributions visually separate steamers? | Fix data or walk away |
| After Week 3 | AUC > 0.60 and model beats baselines after costs? | Iterate features or walk away |
| After Week 4 | Paper trading matches backtest over 50+ races? | Diagnose divergence — do **not** go live |

---

## What's NOT built yet

- Live integration of paper_trader with live_recorder listener (next phase)
- Real money execution with position/exposure guardrails (after paper proves edge)
- Model retraining pipeline / drift monitoring
- Multi-model ensemble per market phase

---

## Safety rules (non-negotiable)

1. No live money until paper trading matches backtest.
2. No live trading without `config.MAX_DAILY_LOSS` guard active.
3. No model changes without re-running walk-forward validation.
4. Every bet logged. Every error logged. No silent failures.
5. Kill file (`kill.flag`) halts the bot within 1 second. Dashboard has the button.
