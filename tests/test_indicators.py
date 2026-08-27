import numpy as np
import pandas as pd
import pytest

from gold_ea.indicators import atr, donchian, ema, true_range


@pytest.fixture
def ohlc():
    return pd.DataFrame(
        {
            "open": [10, 11, 12, 11, 13, 14, 13, 15],
            "high": [11, 12, 13, 12, 14, 15, 14, 16],
            "low": [9, 10, 11, 10, 12, 13, 12, 14],
            "close": [10.5, 11.5, 12.5, 11.0, 13.5, 14.5, 13.0, 15.5],
        }
    )


def test_ema_matches_pandas(ohlc):
    result = ema(ohlc["close"], 3)
    expected = ohlc["close"].ewm(span=3, adjust=False).mean()
    pd.testing.assert_series_equal(result, expected)


def test_ema_invalid_period(ohlc):
    with pytest.raises(ValueError):
        ema(ohlc["close"], 0)


def test_true_range_first_bar_is_high_low(ohlc):
    tr = true_range(ohlc)
    assert tr.iloc[0] == pytest.approx(ohlc["high"].iloc[0] - ohlc["low"].iloc[0])


def test_true_range_uses_prev_close():
    df = pd.DataFrame(
        {"open": [10, 10], "high": [11, 20], "low": [9, 10], "close": [10, 15]}
    )
    tr = true_range(df)
    # bar 2: max(20-10, |20-10|, |10-10|) = 10
    assert tr.iloc[1] == pytest.approx(10.0)


def test_atr_is_positive_and_smoothed(ohlc):
    result = atr(ohlc, period=3)
    assert (result > 0).all()
    assert len(result) == len(ohlc)


def test_atr_invalid_period(ohlc):
    with pytest.raises(ValueError):
        atr(ohlc, 0)


def test_donchian_channel_bounds(ohlc):
    dc = donchian(ohlc, period=3)
    # First two rows are NaN (min_periods == period).
    assert dc["upper"].iloc[:2].isna().all()
    # Row index 2 should span highs of first 3 bars.
    assert dc["upper"].iloc[2] == pytest.approx(max(ohlc["high"].iloc[:3]))
    assert dc["lower"].iloc[2] == pytest.approx(min(ohlc["low"].iloc[:3]))
    assert dc["mid"].iloc[2] == pytest.approx(
        (dc["upper"].iloc[2] + dc["lower"].iloc[2]) / 2
    )
