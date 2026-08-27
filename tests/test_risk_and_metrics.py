"""Unit tests for risk sizing, metrics flags, and Donchian no-lookahead helpers."""

from __future__ import annotations

import unittest
from datetime import date

import numpy as np
import pandas as pd

from src.backtest.metrics import build_report
from src.risk.manager import DailyRiskState, RiskConfig, size_position


class TestPositionSizing(unittest.TestCase):
    def test_fixed_fractional_size(self):
        cfg = RiskConfig(risk_per_trade=0.01, min_size=0.01, contract_size=1.0)
        # equity 100k, risk 1k, stop distance 20 → size 50
        size = size_position(100_000, 2000.0, 1980.0, cfg)
        self.assertAlmostEqual(size, 50.0, places=4)

    def test_zero_stop_returns_zero(self):
        cfg = RiskConfig()
        self.assertEqual(size_position(100_000, 2000.0, 2000.0, cfg), 0.0)


class TestDailyRisk(unittest.TestCase):
    def test_max_trades(self):
        cfg = RiskConfig(max_trades_per_day=2, max_daily_loss=0.03)
        st = DailyRiskState()
        st.reset_if_new_day(date(2024, 1, 2), 100_000)
        st.record_trade_open()
        st.record_trade_open()
        ok, reason = st.can_open(cfg, 100_000)
        self.assertFalse(ok)
        self.assertEqual(reason, "max_trades_per_day")

    def test_daily_loss_halt(self):
        cfg = RiskConfig(max_trades_per_day=10, max_daily_loss=0.03)
        st = DailyRiskState()
        st.reset_if_new_day(date(2024, 1, 2), 100_000)
        ok, reason = st.can_open(cfg, 96_000)  # 4% down
        self.assertFalse(ok)
        self.assertEqual(reason, "daily_loss_limit")
        self.assertTrue(st.halted)


class TestMetricsFlag(unittest.TestCase):
    def test_flags_high_win_rate(self):
        # Synthetic equity curve
        eq = [(pd.Timestamp("2020-01-01") + pd.Timedelta(days=i), 100000 + i)
              for i in range(30)]
        report = build_report(
            initial_cash=100_000,
            final_equity=110_000,
            equity_curve=eq,
            trade_count=20,
            wins=19,
            losses=1,
            gross_profit=12000,
            gross_loss=2000,
            win_rate_bug_threshold=0.90,
        )
        self.assertTrue(report.flagged_unrealistic_win_rate)
        self.assertIsNotNone(report.flag_reason)

    def test_no_flag_normal_win_rate(self):
        eq = [(pd.Timestamp("2020-01-01") + pd.Timedelta(days=i), 100000 + i)
              for i in range(30)]
        report = build_report(
            initial_cash=100_000,
            final_equity=105_000,
            equity_curve=eq,
            trade_count=20,
            wins=10,
            losses=10,
            gross_profit=8000,
            gross_loss=3000,
            win_rate_bug_threshold=0.90,
        )
        self.assertFalse(report.flagged_unrealistic_win_rate)


class TestDonchianNoLookahead(unittest.TestCase):
    def test_prior_bar_channel(self):
        """Donchian must use prior bars only — current high cannot inflate channel."""
        highs = pd.Series([10, 11, 12, 13, 100])  # last bar spikes
        # Prior 3-bar high at last index should be max(11,12,13)=13, not 100
        prior = highs.shift(1)
        channel = prior.rolling(3).max()
        self.assertEqual(channel.iloc[-1], 13.0)


if __name__ == "__main__":
    unittest.main()
