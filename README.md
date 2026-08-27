# XAUUSD Donchian + EMA Trend Breakout Bot

Python algorithmic trading research stack for gold, using a Donchian-channel breakout filtered by EMA trend, with ATR-based risk management and walk-forward validation.

## Strategy (no martingale / grid / averaging)

1. **Trend filter:** Fast EMA(50) vs Slow EMA(200). Longs only in uptrend; shorts only in downtrend.
2. **Entry:** Close breakout beyond the prior N-bar Donchian high/low (default N=20). The channel uses *prior* bars only (`high(-1)` / `low(-1)`) to avoid lookahead.
3. **Optional confirmation:** Breakout candle must close in the top/bottom X% of its range (default 25%).
4. **Exits:** ATR stop (multiplier configurable) and take-profit at a configurable risk:reward multiple of the stop distance.
5. **Sizing:** Fixed fraction of equity risked per trade (`risk_per_trade`). One position at a time — no averaging into losers.
6. **Daily guards:** Max daily loss halt and max trades per day.

## Data source

**Yahoo Finance — `GC=F` (COMEX Gold Futures).**

Spot `XAUUSD` is not reliably available via free Yahoo endpoints. COMEX gold futures (`GC=F`) are the standard liquid USD/oz proxy used here for multi-year OHLCV. Default history starts `2019-01-01` (~6–7+ years covering trends and ranges). Data is cached under `data/GC_F_daily.csv`.

Transaction costs modeled in backtests:
- Commission: 0.02% of notional per side
- Half-spread: $0.40 / oz
- Extra slippage: $0.10 / oz

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Run full-period backtest

```bash
python3 run_backtest.py --config configs/default.yaml
```

Writes `results/full_backtest.json` and `results/full_backtest.txt`.

## Run walk-forward test

Optimizes a small parameter grid on each in-sample window, then validates on the following unseen window:

```bash
python3 run_walk_forward.py --config configs/default.yaml
```

Writes `results/walk_forward.json`.

## Metrics reported

Win rate, profit factor, Sharpe ratio, max drawdown, total trades, net PnL / return.  
Any run with **≥10 trades and win rate ≥90%** is flagged as a likely bug or lookahead error — not a discovery.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## Project layout

```
configs/default.yaml     # strategy, risk, costs, walk-forward grid
src/data/fetch.py        # Yahoo Finance download + cache
src/strategy/donchian_ema.py
src/risk/manager.py      # sizing + daily limits
src/backtest/engine.py   # backtrader wiring + spread/slippage
src/backtest/metrics.py
src/backtest/walk_forward.py
run_backtest.py
run_walk_forward.py
```

## Disclaimer

This is research / education software. Past backtests are not predictive. Do not remove daily loss limits or position-sizing safeguards to "increase profits." Results are produced only by running the backtest — they are never fabricated in docs.
