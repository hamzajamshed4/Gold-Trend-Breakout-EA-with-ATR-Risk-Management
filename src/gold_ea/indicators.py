"""Technical indicators used by the Gold Trend Breakout EA.

All functions operate on pandas Series/DataFrames and return values aligned to
the input index so they can be composed directly in the strategy layer.
"""

from __future__ import annotations

import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average.

    Uses the standard smoothing factor ``2 / (period + 1)``.
    """
    if period < 1:
        raise ValueError("ema period must be >= 1")
    return series.ewm(span=period, adjust=False).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    """True range for each bar.

    ``max(high-low, |high-prev_close|, |low-prev_close|)``.
    """
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # First bar has no previous close; fall back to high-low range.
    tr.iloc[0] = (high.iloc[0] - low.iloc[0])
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range using Wilder's smoothing (RMA)."""
    if period < 1:
        raise ValueError("atr period must be >= 1")
    tr = true_range(df)
    # Wilder's smoothing == EMA with alpha = 1/period.
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def donchian(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """Donchian channel: rolling highest high and lowest low.

    The returned frame has ``upper``, ``lower`` and ``mid`` columns. Values use
    only completed bars (min_periods == period) so early bars are NaN.
    """
    if period < 1:
        raise ValueError("donchian period must be >= 1")
    upper = df["high"].rolling(window=period, min_periods=period).max()
    lower = df["low"].rolling(window=period, min_periods=period).min()
    mid = (upper + lower) / 2.0
    return pd.DataFrame({"upper": upper, "lower": lower, "mid": mid})
