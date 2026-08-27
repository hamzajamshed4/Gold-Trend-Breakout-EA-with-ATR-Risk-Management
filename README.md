# Gold-Trend-Breakout-EA-with-ATR-Risk-Management

A trend-breakout **Expert Advisor (EA)** strategy for gold (XAUUSD) with
**ATR-based risk management**, implemented as a fully testable Python
backtester.

The original EA concept targets MetaTrader/MQL5, which cannot run headless on
Linux. This repository reimplements the same trading logic in a vectorized,
reproducible form so the strategy can be developed, tested, and backtested in
any Python environment (including Cloud Agents).

## Strategy

- **Breakout entry** — enter when price closes beyond the prior N-bar Donchian
  channel (breakout of the recent high/low).
- **Trend filter** — an EMA keeps trades aligned with the dominant direction
  (longs only above the EMA, shorts only below).
- **ATR risk management**
  - Stop-loss distance = `sl_atr_mult × ATR` at entry.
  - Position size is chosen so a stop-out loses exactly `risk_per_trade` of
    equity (default 1%).
  - Take-profit distance = `tp_atr_mult × ATR` (optional).
  - Optional ATR **trailing stop** that ratchets in the trade's favour.

Signals are computed from the *prior* completed bar's channel to avoid
look-ahead bias.

## Quickstart

```bash
# One-time setup (creates .venv, installs deps + package)
bash scripts/install.sh
source .venv/bin/activate

# Run a backtest on deterministic synthetic gold data
python -m gold_ea.cli --bars 2000 --out-dir artifacts

# Or backtest a real XAUUSD OHLC CSV (columns: time,open,high,low,close)
python -m gold_ea.cli --csv path/to/xauusd_h1.csv --out-dir artifacts
```

Artifacts written to `--out-dir`:

- `metrics.json` — performance metrics
- `trades.csv` — the full trade log
- `equity_curve.png` — price with trade markers + equity curve

### Useful options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--breakout-period` | 20 | Donchian breakout lookback |
| `--trend-period` | 100 | EMA trend filter period |
| `--atr-period` | 14 | ATR period |
| `--risk-per-trade` | 0.01 | Fraction of equity risked per trade |
| `--sl-atr-mult` | 2.0 | Stop-loss distance in ATRs |
| `--tp-atr-mult` | 4.0 | Take-profit distance in ATRs (0 disables) |
| `--trail-atr-mult` | 0.0 | ATR trailing stop (0 disables) |

## Development

```bash
source .venv/bin/activate
pytest          # run the test suite
```

## Project layout

```
src/gold_ea/
  indicators.py   # ATR (Wilder), EMA, Donchian channel
  data.py         # synthetic gold generator + CSV loader
  strategy.py     # breakout + trend-filter signal generation
  backtest.py     # bar-by-bar engine with ATR position sizing & stops
  report.py       # JSON/CSV export and equity/price charts
  cli.py          # command-line entry point
tests/            # pytest suite
scripts/install.sh
.cursor/environment.json
```
