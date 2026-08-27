"""Gold Trend Breakout EA with ATR Risk Management.

A backtestable Python implementation of a trend-breakout Expert Advisor for
gold (XAUUSD). The original strategy targets MetaTrader/MQL5, which cannot run
headless on Linux, so this package reimplements the same trading logic in a
vectorized, testable form that runs anywhere Python does.
"""

from .indicators import atr, donchian, ema
from .strategy import StrategyConfig, generate_signals
from .backtest import BacktestConfig, BacktestResult, run_backtest

__version__ = "0.1.0"

__all__ = [
    "atr",
    "donchian",
    "ema",
    "StrategyConfig",
    "generate_signals",
    "BacktestConfig",
    "BacktestResult",
    "run_backtest",
    "__version__",
]
