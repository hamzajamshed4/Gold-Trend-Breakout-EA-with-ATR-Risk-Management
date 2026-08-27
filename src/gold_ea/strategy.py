"""Trend-breakout signal generation.

Entry logic mirrors a classic gold breakout EA:

* Donchian breakout of the prior N-bar high/low identifies a breakout.
* An EMA trend filter keeps trades aligned with the dominant direction.

Signals are intentionally computed from *prior* bar levels to avoid look-ahead
bias: a breakout at bar ``t`` is measured against the channel formed by bars
ending at ``t-1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .indicators import atr, donchian, ema


@dataclass(frozen=True)
class StrategyConfig:
    breakout_period: int = 20
    trend_period: int = 100
    atr_period: int = 14
    allow_long: bool = True
    allow_short: bool = True

    def __post_init__(self) -> None:
        for name in ("breakout_period", "trend_period", "atr_period"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")


def generate_signals(df: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
    """Return the input frame augmented with indicator and signal columns.

    Adds: ``atr``, ``dc_upper``, ``dc_lower``, ``ema_trend`` and ``signal``
    (+1 long, -1 short, 0 flat).
    """
    out = df.copy()
    out["atr"] = atr(out, config.atr_period)

    dc = donchian(out, config.breakout_period)
    # Compare against the *prior* completed channel to avoid look-ahead.
    out["dc_upper"] = dc["upper"].shift(1)
    out["dc_lower"] = dc["lower"].shift(1)
    out["ema_trend"] = ema(out["close"], config.trend_period)

    long_break = out["close"] > out["dc_upper"]
    short_break = out["close"] < out["dc_lower"]
    uptrend = out["close"] > out["ema_trend"]
    downtrend = out["close"] < out["ema_trend"]

    signal = pd.Series(0, index=out.index, dtype=int)
    if config.allow_long:
        signal[long_break & uptrend] = 1
    if config.allow_short:
        signal[short_break & downtrend] = -1

    out["signal"] = signal
    return out
