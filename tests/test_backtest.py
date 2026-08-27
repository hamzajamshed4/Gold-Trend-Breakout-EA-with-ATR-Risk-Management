import numpy as np
import pandas as pd
import pytest

from gold_ea.backtest import BacktestConfig, _position_size, run_backtest
from gold_ea.data import generate_synthetic_gold
from gold_ea.strategy import StrategyConfig, generate_signals


def test_position_size_risks_expected_cash():
    # Risk 1% of 10k over a 5.0 stop distance -> 20 units risks exactly 100.
    size = _position_size(equity=10_000, risk_per_trade=0.01, stop_distance=5.0,
                          contract_size=1.0)
    assert size == pytest.approx(20.0)
    # Losing the full stop distance loses ~1% of equity.
    assert size * 5.0 == pytest.approx(100.0)


def test_position_size_zero_when_no_stop():
    assert _position_size(10_000, 0.01, 0.0, 1.0) == 0.0


def test_signals_have_no_lookahead():
    df = generate_synthetic_gold(bars=300, seed=1)
    sig = generate_signals(df, StrategyConfig())
    # dc_upper/lower are shifted, so the first breakout window is NaN.
    assert sig["dc_upper"].iloc[0] != sig["dc_upper"].iloc[0]  # NaN check
    assert set(sig["signal"].unique()).issubset({-1, 0, 1})


def test_backtest_runs_and_produces_trades():
    df = generate_synthetic_gold(bars=1500, seed=42)
    result = run_backtest(df)
    assert result.metrics["num_trades"] > 0
    assert len(result.equity_curve) == len(df)
    assert result.metrics["final_equity"] > 0
    # Every closed trade has an exit.
    for t in result.trades:
        assert t.exit_price is not None
        assert t.exit_reason != ""


def test_backtest_is_deterministic():
    df = generate_synthetic_gold(bars=800, seed=7)
    r1 = run_backtest(df)
    r2 = run_backtest(df)
    assert r1.metrics == r2.metrics
    pd.testing.assert_series_equal(r1.equity_curve, r2.equity_curve)


def test_risk_bounds_single_trade_loss():
    # With a wide ATR stop and no target, a losing trade should lose roughly
    # risk_per_trade * equity (plus slippage from intrabar fills).
    df = generate_synthetic_gold(bars=1500, seed=42)
    config = BacktestConfig(risk_per_trade=0.02, tp_atr_mult=0.0)
    result = run_backtest(df, config)
    losses = [t.pnl for t in result.trades if t.exit_reason == "stop" and t.pnl < 0]
    assert losses, "expected at least one stop-out"
    # Stop losses should be close to the 2% risk budget at entry equity scale.
    worst = min(losses)
    assert worst > -config.initial_equity * 0.05


def test_synthetic_data_shape_and_validity():
    df = generate_synthetic_gold(bars=500, seed=3)
    assert list(df.columns) == ["open", "high", "low", "close"]
    assert len(df) == 500
    assert (df["high"] >= df["low"]).all()
    assert (df["close"] > 0).all()
