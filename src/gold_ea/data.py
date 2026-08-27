"""Market data loading and synthetic data generation.

The backtester runs fully offline by default using a deterministic synthetic
gold price series. A CSV loader is provided for real XAUUSD OHLC data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("open", "high", "low", "close")


def generate_synthetic_gold(
    bars: int = 1500,
    start: str = "2020-01-01",
    freq: str = "h",
    start_price: float = 1500.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic synthetic XAUUSD OHLC series.

    The generator layers slow trend regimes on top of random-walk noise so the
    breakout strategy has both trending and ranging conditions to trade. It is
    seeded, so results are reproducible across runs and machines.
    """
    if bars < 10:
        raise ValueError("need at least 10 bars")

    rng = np.random.default_rng(seed)
    index = pd.date_range(start=start, periods=bars, freq=freq)

    # Piecewise drift: alternating trend regimes give clear breakouts.
    regime_len = max(50, bars // 12)
    drift = np.zeros(bars)
    sign = 1.0
    for i in range(0, bars, regime_len):
        magnitude = rng.uniform(0.02, 0.10) * sign
        drift[i : i + regime_len] = magnitude
        sign *= -1.0

    noise = rng.normal(0.0, 1.2, size=bars)
    returns = drift + noise
    close = start_price + np.cumsum(returns)
    close = np.maximum(close, 100.0)  # gold never goes negative

    # Build plausible OHLC around each close.
    prev_close = np.concatenate([[start_price], close[:-1]])
    open_ = prev_close + rng.normal(0.0, 0.3, size=bars)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.0, 0.8, size=bars))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.0, 0.8, size=bars))

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close},
        index=index,
    )
    df.index.name = "time"
    return df


def load_csv(path: str) -> pd.DataFrame:
    """Load an OHLC CSV.

    Requires ``open``, ``high``, ``low``, ``close`` columns (case-insensitive).
    A ``time``/``date``/``datetime`` column, if present, becomes the index.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    time_col = next(
        (c for c in ("time", "date", "datetime", "timestamp") if c in df.columns),
        None,
    )
    if time_col is not None:
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.set_index(time_col)
        df.index.name = "time"

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    return df[list(REQUIRED_COLUMNS)].astype(float)
