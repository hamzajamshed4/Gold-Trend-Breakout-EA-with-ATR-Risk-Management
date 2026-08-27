"""Fetch and cache historical gold OHLCV data.

Primary source: Yahoo Finance ticker GC=F (COMEX Gold Futures).
GC=F is used as a liquid proxy for spot XAUUSD when broker spot feeds
are not available. Prices are USD per troy ounce.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance MultiIndex columns to a flat OHLCV schema."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [str(c[0]).lower() for c in df.columns]
    else:
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]

    rename = {
        "adj close": "close",
        "adj_close": "close",
    }
    df = df.rename(columns=rename)

    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Downloaded data missing columns: {missing}")

    return df[required]


def fetch_xauusd(
    symbol: str = "GC=F",
    start: str = "2019-01-01",
    end: Optional[str] = None,
    interval: str = "1d",
    cache_path: Optional[str] = "data/GC_F_daily.csv",
    force_download: bool = False,
) -> pd.DataFrame:
    """Download OHLCV for gold and optionally cache to CSV.

    Parameters
    ----------
    symbol:
        Yahoo Finance ticker. Default ``GC=F`` (COMEX gold futures).
    start, end:
        Inclusive ISO date strings. ``end=None`` means today.
    interval:
        Yahoo interval (``1d`` recommended for multi-year history).
    cache_path:
        Local CSV path. If the file exists and ``force_download`` is False,
        cached data is reused.
    force_download:
        Ignore cache and re-download.
    """
    cache = Path(cache_path) if cache_path else None

    if cache and cache.exists() and not force_download:
        logger.info("Loading cached data from %s", cache)
        df = pd.read_csv(cache, parse_dates=["datetime"], index_col="datetime")
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df.sort_index()

    logger.info(
        "Downloading %s from Yahoo Finance (%s → %s, interval=%s)",
        symbol,
        start,
        end or "today",
        interval,
    )
    raw = yf.download(
        symbol,
        start=start,
        end=end,
        interval=interval,
        progress=False,
        auto_adjust=True,
        threads=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(
            f"No data returned for {symbol}. Check ticker, date range, and network."
        )

    df = _flatten_columns(raw)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index()
    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0).astype(float)

    # Basic sanity filters for gold: positive prices, high >= low
    df = df[(df["close"] > 0) & (df["high"] >= df["low"])]

    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out = df.copy()
        out.index.name = "datetime"
        out.to_csv(cache)
        logger.info("Cached %d bars to %s", len(out), cache)

    return df


def load_ohlcv(path: str) -> pd.DataFrame:
    """Load a previously cached OHLCV CSV."""
    df = pd.read_csv(path, parse_dates=["datetime"], index_col="datetime")
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df.sort_index()
