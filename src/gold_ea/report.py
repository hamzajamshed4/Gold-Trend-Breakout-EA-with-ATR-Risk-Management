"""Reporting helpers: JSON export and equity-curve / price charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt  # noqa: E402

from .backtest import BacktestResult  # noqa: E402


def save_metrics_json(result: BacktestResult, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(result.metrics, fh, indent=2, default=str)


def save_trades_csv(result: BacktestResult, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rows = [
        "direction,entry_time,entry_price,exit_time,exit_price,size,pnl,exit_reason"
    ]
    for t in result.trades:
        rows.append(
            f"{t.direction},{t.entry_time},{t.entry_price:.4f},{t.exit_time},"
            f"{'' if t.exit_price is None else f'{t.exit_price:.4f}'},"
            f"{t.size:.4f},{t.pnl:.4f},{t.exit_reason}"
        )
    Path(path).write_text("\n".join(rows) + "\n")


def save_equity_chart(result: BacktestResult, path: str) -> None:
    """Render price with trade markers plus the equity curve."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    signals = result.signals

    fig, (ax_price, ax_eq) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    ax_price.plot(signals.index, signals["close"], label="XAUUSD close",
                  color="#b8860b", linewidth=0.9)
    if "ema_trend" in signals:
        ax_price.plot(signals.index, signals["ema_trend"], label="EMA trend",
                      color="#1f77b4", linewidth=0.8, alpha=0.8)

    longs = [t for t in result.trades if t.direction == 1]
    shorts = [t for t in result.trades if t.direction == -1]
    if longs:
        ax_price.scatter([t.entry_time for t in longs],
                         [t.entry_price for t in longs],
                         marker="^", color="green", s=28, label="Long entry", zorder=5)
    if shorts:
        ax_price.scatter([t.entry_time for t in shorts],
                         [t.entry_price for t in shorts],
                         marker="v", color="red", s=28, label="Short entry", zorder=5)
    ax_price.set_ylabel("Price")
    ax_price.set_title("Gold Trend Breakout EA - Price & Trades")
    ax_price.legend(loc="upper left", fontsize=8)
    ax_price.grid(alpha=0.3)

    ax_eq.plot(result.equity_curve.index, result.equity_curve.values,
               color="#2ca02c", linewidth=1.0)
    ax_eq.set_ylabel("Equity")
    ax_eq.set_title(
        f"Equity curve  |  return {result.metrics['total_return']:.1%}  "
        f"|  max DD {result.metrics['max_drawdown']:.1%}"
    )
    ax_eq.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
