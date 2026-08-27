"""Performance metrics and sanity checks for backtest results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd


@dataclass
class PerformanceReport:
    total_return_pct: float
    final_equity: float
    initial_cash: float
    net_pnl: float
    total_trades: int
    wins: int
    losses: int
    win_rate: float
    profit_factor: float
    sharpe_ratio: float
    max_drawdown_pct: float
    avg_trade_pnl: float
    gross_profit: float
    gross_loss: float
    flagged_unrealistic_win_rate: bool
    flag_reason: Optional[str]
    start: Optional[str] = None
    end: Optional[str] = None
    params: Optional[dict] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _max_drawdown_pct(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    dd = (equity - peak) / peak.replace(0, np.nan)
    return float(abs(dd.min()) * 100.0) if len(dd) else 0.0


def _sharpe_ratio(equity: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized Sharpe from daily equity returns (rf≈0)."""
    if len(equity) < 3:
        return 0.0
    rets = equity.pct_change().dropna()
    if rets.std() == 0 or rets.empty:
        return 0.0
    return float(np.sqrt(periods_per_year) * rets.mean() / rets.std())


def build_report(
    initial_cash: float,
    final_equity: float,
    equity_curve: list[tuple],
    trade_count: int,
    wins: int,
    losses: int,
    gross_profit: float,
    gross_loss: float,
    win_rate_bug_threshold: float = 0.90,
    start: Optional[str] = None,
    end: Optional[str] = None,
    params: Optional[dict] = None,
) -> PerformanceReport:
    net_pnl = final_equity - initial_cash
    total_return_pct = (net_pnl / initial_cash) * 100.0 if initial_cash else 0.0
    win_rate = (wins / trade_count) if trade_count else 0.0
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    if equity_curve:
        eq = pd.Series(
            {ts: val for ts, val in equity_curve},
            dtype=float,
        ).sort_index()
    else:
        eq = pd.Series(dtype=float)

    sharpe = _sharpe_ratio(eq)
    mdd = _max_drawdown_pct(eq)
    avg_trade = net_pnl / trade_count if trade_count else 0.0

    flagged = False
    flag_reason = None
    if trade_count >= 10 and win_rate >= win_rate_bug_threshold:
        flagged = True
        flag_reason = (
            f"Win rate {win_rate:.1%} with {trade_count} trades exceeds "
            f"{win_rate_bug_threshold:.0%} threshold — likely bug or lookahead, "
            "not a discovery."
        )

    # Clamp inf for JSON serialization
    if profit_factor == float("inf"):
        pf_out = 999.0
    else:
        pf_out = float(profit_factor)

    return PerformanceReport(
        total_return_pct=round(total_return_pct, 4),
        final_equity=round(final_equity, 2),
        initial_cash=round(initial_cash, 2),
        net_pnl=round(net_pnl, 2),
        total_trades=int(trade_count),
        wins=int(wins),
        losses=int(losses),
        win_rate=round(win_rate, 4),
        profit_factor=round(pf_out, 4),
        sharpe_ratio=round(sharpe, 4),
        max_drawdown_pct=round(mdd, 4),
        avg_trade_pnl=round(avg_trade, 4),
        gross_profit=round(gross_profit, 2),
        gross_loss=round(gross_loss, 2),
        flagged_unrealistic_win_rate=flagged,
        flag_reason=flag_reason,
        start=start,
        end=end,
        params=params,
    )


def format_report(report: PerformanceReport, title: str = "Backtest Report") -> str:
    lines = [
        f"=== {title} ===",
        f"Period: {report.start} → {report.end}",
        f"Initial cash:     {report.initial_cash:,.2f}",
        f"Final equity:     {report.final_equity:,.2f}",
        f"Net PnL:          {report.net_pnl:,.2f}",
        f"Total return:     {report.total_return_pct:.2f}%",
        f"Total trades:     {report.total_trades}",
        f"Wins / Losses:    {report.wins} / {report.losses}",
        f"Win rate:         {report.win_rate:.2%}",
        f"Profit factor:    {report.profit_factor:.4f}",
        f"Sharpe ratio:     {report.sharpe_ratio:.4f}",
        f"Max drawdown:     {report.max_drawdown_pct:.2f}%",
        f"Avg trade PnL:    {report.avg_trade_pnl:.4f}",
    ]
    if report.params:
        lines.append(f"Params: {report.params}")
    if report.flagged_unrealistic_win_rate:
        lines.append(f"⚠️  FLAG: {report.flag_reason}")
    return "\n".join(lines)
