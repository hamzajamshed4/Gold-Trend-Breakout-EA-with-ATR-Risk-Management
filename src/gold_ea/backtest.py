"""Bar-by-bar backtest engine with ATR risk management.

Risk model (per trade):

* Stop-loss distance = ``sl_atr_mult * ATR`` at entry.
* Position size is chosen so that hitting the stop loses exactly
  ``risk_per_trade`` fraction of current equity.
* Take-profit distance = ``tp_atr_mult * ATR`` (0 disables it).
* Optional ATR trailing stop ratchets the stop in the trade's favour.

The engine holds at most one position at a time and evaluates stop/target
intrabar using each bar's high/low.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .strategy import StrategyConfig, generate_signals


@dataclass(frozen=True)
class BacktestConfig:
    initial_equity: float = 10_000.0
    risk_per_trade: float = 0.01  # 1% of equity risked per trade
    sl_atr_mult: float = 2.0
    tp_atr_mult: float = 4.0  # 0 disables the take profit
    trail_atr_mult: float = 0.0  # 0 disables the trailing stop
    contract_size: float = 1.0  # units of gold per lot of size 1.0
    commission_per_unit: float = 0.0
    strategy: StrategyConfig = field(default_factory=StrategyConfig)

    def __post_init__(self) -> None:
        if self.initial_equity <= 0:
            raise ValueError("initial_equity must be > 0")
        if not 0 < self.risk_per_trade < 1:
            raise ValueError("risk_per_trade must be between 0 and 1")
        if self.sl_atr_mult <= 0:
            raise ValueError("sl_atr_mult must be > 0")


@dataclass
class Trade:
    direction: int  # +1 long, -1 short
    entry_time: pd.Timestamp
    entry_price: float
    size: float
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    pnl: float = 0.0
    exit_reason: str = ""


@dataclass
class BacktestResult:
    trades: List[Trade]
    equity_curve: pd.Series
    metrics: dict
    signals: pd.DataFrame

    def summary(self) -> str:
        m = self.metrics
        lines = [
            "Gold Trend Breakout EA - Backtest Summary",
            "=" * 44,
            f"Bars processed      : {m['bars']}",
            f"Trades              : {m['num_trades']}",
            f"Win rate            : {m['win_rate']:.1%}",
            f"Total return        : {m['total_return']:.2%}",
            f"Final equity        : {m['final_equity']:.2f}",
            f"Max drawdown        : {m['max_drawdown']:.2%}",
            f"Profit factor       : {m['profit_factor']:.2f}",
            f"Sharpe (annualized) : {m['sharpe']:.2f}",
            f"Avg trade PnL       : {m['avg_trade_pnl']:.2f}",
        ]
        return "\n".join(lines)


def _position_size(equity: float, risk_per_trade: float, stop_distance: float,
                   contract_size: float) -> float:
    """Units of gold so that a stop-out loses ``risk_per_trade`` of equity."""
    risk_cash = equity * risk_per_trade
    per_unit_risk = stop_distance * contract_size
    if per_unit_risk <= 0:
        return 0.0
    return risk_cash / per_unit_risk


def run_backtest(df: pd.DataFrame, config: Optional[BacktestConfig] = None) -> BacktestResult:
    """Run the trend-breakout backtest over an OHLC frame."""
    config = config or BacktestConfig()
    data = generate_signals(df, config.strategy)

    equity = config.initial_equity
    equity_points: List[float] = []
    trades: List[Trade] = []

    open_trade: Optional[Trade] = None
    stop_price = 0.0
    target_price = 0.0

    highs = data["high"].to_numpy()
    lows = data["low"].to_numpy()
    closes = data["close"].to_numpy()
    atrs = data["atr"].to_numpy()
    signals = data["signal"].to_numpy()
    times = data.index

    def close_trade(trade: Trade, price: float, time, reason: str) -> float:
        gross = trade.direction * (price - trade.entry_price) * trade.size * config.contract_size
        commission = config.commission_per_unit * trade.size * config.contract_size * 2
        pnl = gross - commission
        trade.exit_price = price
        trade.exit_time = time
        trade.pnl = pnl
        trade.exit_reason = reason
        return pnl

    for i in range(len(data)):
        price_close = closes[i]
        cur_atr = atrs[i]

        # Manage an open position first (intrabar stop/target checks).
        if open_trade is not None:
            exit_price = None
            reason = ""
            if open_trade.direction == 1:
                if lows[i] <= stop_price:
                    exit_price, reason = stop_price, "stop"
                elif target_price > 0 and highs[i] >= target_price:
                    exit_price, reason = target_price, "target"
            else:
                if highs[i] >= stop_price:
                    exit_price, reason = stop_price, "stop"
                elif target_price > 0 and lows[i] <= target_price:
                    exit_price, reason = target_price, "target"

            if exit_price is not None:
                equity += close_trade(open_trade, exit_price, times[i], reason)
                trades.append(open_trade)
                open_trade = None
            else:
                # Trailing stop ratchet using current ATR.
                if config.trail_atr_mult > 0 and not np.isnan(cur_atr):
                    if open_trade.direction == 1:
                        new_stop = price_close - config.trail_atr_mult * cur_atr
                        stop_price = max(stop_price, new_stop)
                    else:
                        new_stop = price_close + config.trail_atr_mult * cur_atr
                        stop_price = min(stop_price, new_stop)

                # Exit on opposite signal.
                if signals[i] == -open_trade.direction:
                    equity += close_trade(open_trade, price_close, times[i], "reverse")
                    trades.append(open_trade)
                    open_trade = None

        # Consider a new entry when flat.
        if open_trade is None and signals[i] != 0 and not np.isnan(cur_atr) and cur_atr > 0:
            direction = int(signals[i])
            stop_distance = config.sl_atr_mult * cur_atr
            size = _position_size(equity, config.risk_per_trade, stop_distance,
                                  config.contract_size)
            if size > 0:
                open_trade = Trade(
                    direction=direction,
                    entry_time=times[i],
                    entry_price=price_close,
                    size=size,
                )
                if direction == 1:
                    stop_price = price_close - stop_distance
                    target_price = (price_close + config.tp_atr_mult * cur_atr
                                    if config.tp_atr_mult > 0 else 0.0)
                else:
                    stop_price = price_close + stop_distance
                    target_price = (price_close - config.tp_atr_mult * cur_atr
                                    if config.tp_atr_mult > 0 else 0.0)

        equity_points.append(equity)

    # Close any residual position at the last close.
    if open_trade is not None:
        equity += close_trade(open_trade, closes[-1], times[-1], "eod")
        trades.append(open_trade)
        equity_points[-1] = equity

    equity_curve = pd.Series(equity_points, index=data.index, name="equity")
    metrics = _compute_metrics(equity_curve, trades, config)
    return BacktestResult(trades=trades, equity_curve=equity_curve,
                          metrics=metrics, signals=data)


def _compute_metrics(equity_curve: pd.Series, trades: List[Trade],
                     config: BacktestConfig) -> dict:
    initial = config.initial_equity
    final = float(equity_curve.iloc[-1]) if len(equity_curve) else initial

    pnls = np.array([t.pnl for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]

    gross_profit = float(wins.sum()) if wins.size else 0.0
    gross_loss = float(-losses.sum()) if losses.size else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0

    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    max_dd = float(drawdown.min()) if len(drawdown) else 0.0

    returns = equity_curve.pct_change().dropna()
    if len(returns) > 1 and returns.std() > 0:
        # Assume hourly bars -> annualization factor of sqrt(24*365).
        sharpe = float(np.sqrt(24 * 365) * returns.mean() / returns.std())
    else:
        sharpe = 0.0

    return {
        "bars": int(len(equity_curve)),
        "num_trades": int(len(trades)),
        "win_rate": float(wins.size / len(trades)) if trades else 0.0,
        "total_return": float(final / initial - 1.0),
        "final_equity": final,
        "max_drawdown": max_dd,
        "profit_factor": profit_factor,
        "sharpe": sharpe,
        "avg_trade_pnl": float(pnls.mean()) if pnls.size else 0.0,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
    }
