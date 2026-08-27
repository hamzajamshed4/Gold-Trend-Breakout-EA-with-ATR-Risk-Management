"""Backtrader engine wiring: data feed, commissions, spread/slippage, runners."""

from __future__ import annotations

import logging
from typing import Any, Optional

import backtrader as bt
import pandas as pd

from src.backtest.metrics import PerformanceReport, build_report
from src.strategy.donchian_ema import DonchianEMAStrategy

logger = logging.getLogger(__name__)


class SpreadSlippage(bt.CommInfoBase):
    """Commission model plus fixed per-unit spread/slippage cost.

    ``half_spread`` and ``slippage`` are in price points (USD for gold).
    Charged on both entry and exit via commission = pct * value + fixed*size.
    """

    params = (
        ("commission", 0.0002),
        ("half_spread", 0.40),
        ("slippage", 0.10),
        ("stocklike", True),
        ("commtype", bt.CommInfoBase.COMM_PERC),
        ("percabs", True),
    )

    def _getcommission(self, size, price, pseudoexec):
        pct_cost = abs(size) * price * self.p.commission
        # One-way friction: half-spread + slippage, in currency units per unit size
        friction = abs(size) * (self.p.half_spread + self.p.slippage)
        return pct_cost + friction


def dataframe_to_feed(df: pd.DataFrame) -> bt.feeds.PandasData:
    data = df.copy()
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be DatetimeIndex")
    cols = {c.lower(): c for c in data.columns}
    for need in ("open", "high", "low", "close", "volume"):
        if need not in cols:
            raise ValueError(f"Missing column: {need}")
    feed_df = pd.DataFrame(
        {
            "open": data[cols["open"]],
            "high": data[cols["high"]],
            "low": data[cols["low"]],
            "close": data[cols["close"]],
            "volume": data[cols["volume"]],
            "openinterest": 0.0,
        },
        index=data.index,
    )
    return bt.feeds.PandasData(dataname=feed_df)


def run_backtest(
    df: pd.DataFrame,
    strategy_params: Optional[dict[str, Any]] = None,
    initial_cash: float = 100_000.0,
    commission: float = 0.0002,
    half_spread: float = 0.40,
    slippage: float = 0.10,
    win_rate_bug_threshold: float = 0.90,
    strategy_cls=DonchianEMAStrategy,
) -> tuple[PerformanceReport, bt.Cerebro, Any]:
    """Run a single backtest and return metrics + cerebro + strategy instance."""
    strategy_params = dict(strategy_params or {})

    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(initial_cash)
    # Decide/fill at the same bar's close — standard for daily OHLC research
    cerebro.broker.set_coc(True)
    cerebro.broker.addcommissioninfo(
        SpreadSlippage(
            commission=commission,
            half_spread=half_spread,
            slippage=slippage,
        )
    )
    # Allow shorting for the gold futures proxy
    cerebro.broker.set_shortcash(True)

    feed = dataframe_to_feed(df)
    cerebro.adddata(feed)
    cerebro.addstrategy(strategy_cls, **strategy_params)

    results = cerebro.run()
    strat = results[0]
    final_equity = float(cerebro.broker.getvalue())

    start = str(df.index.min().date()) if len(df) else None
    end = str(df.index.max().date()) if len(df) else None
    # Prefer tradeable-window start when warmup padding was used
    allow_from = strategy_params.get("allow_trade_from")
    if allow_from:
        start = str(allow_from)[:10]

    report = build_report(
        initial_cash=initial_cash,
        final_equity=final_equity,
        equity_curve=list(getattr(strat, "equity_curve", [])),
        trade_count=int(getattr(strat, "trade_count", 0)),
        wins=int(getattr(strat, "wins", 0)),
        losses=int(getattr(strat, "losses", 0)),
        gross_profit=float(getattr(strat, "gross_profit", 0.0)),
        gross_loss=float(getattr(strat, "gross_loss", 0.0)),
        win_rate_bug_threshold=win_rate_bug_threshold,
        start=start,
        end=end,
        params=strategy_params,
    )
    return report, cerebro, strat
