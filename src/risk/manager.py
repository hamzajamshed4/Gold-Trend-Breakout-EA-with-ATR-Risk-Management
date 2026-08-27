"""Risk helpers: position sizing and daily trade/loss limits.

No martingale, no grid, no averaging into losers — one risk unit per entry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional


@dataclass
class RiskConfig:
    risk_per_trade: float = 0.01
    max_daily_loss: float = 0.03
    max_trades_per_day: int = 5
    min_size: float = 0.01
    contract_size: float = 1.0


@dataclass
class DailyRiskState:
    """Tracks per-calendar-day risk budget."""

    day: Optional[date] = None
    day_start_equity: float = 0.0
    trades_today: int = 0
    realized_pnl_today: float = 0.0
    halted: bool = False

    def reset_if_new_day(self, current: date, equity: float) -> None:
        if self.day != current:
            self.day = current
            self.day_start_equity = equity
            self.trades_today = 0
            self.realized_pnl_today = 0.0
            self.halted = False

    def record_trade_open(self) -> None:
        self.trades_today += 1

    def record_realized_pnl(self, pnl: float) -> None:
        self.realized_pnl_today += pnl

    def daily_loss_fraction(self, current_equity: float) -> float:
        if self.day_start_equity <= 0:
            return 0.0
        # Use equity drawdown from day start (covers open + closed)
        return max(0.0, (self.day_start_equity - current_equity) / self.day_start_equity)

    def can_open(self, cfg: RiskConfig, current_equity: float) -> tuple[bool, str]:
        if self.halted:
            return False, "daily_loss_halt"
        if self.trades_today >= cfg.max_trades_per_day:
            return False, "max_trades_per_day"
        loss_frac = self.daily_loss_fraction(current_equity)
        if loss_frac >= cfg.max_daily_loss:
            self.halted = True
            return False, "daily_loss_limit"
        return True, "ok"


def size_position(
    equity: float,
    entry_price: float,
    stop_price: float,
    cfg: RiskConfig,
) -> float:
    """Fixed-fractional size: risk_amount / stop_distance.

    Returns units (ounces for gold proxy). Never averages or scales into losers.
    """
    if equity <= 0 or entry_price <= 0:
        return 0.0

    stop_distance = abs(entry_price - stop_price)
    if stop_distance <= 0:
        return 0.0

    risk_amount = equity * cfg.risk_per_trade
    # Size so that stop_distance * size * contract_size ≈ risk_amount
    raw = risk_amount / (stop_distance * max(cfg.contract_size, 1e-12))
    size = max(cfg.min_size, raw)
    return float(size)
