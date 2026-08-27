"""Command-line entry point for running a backtest.

Examples
--------
Run on deterministic synthetic data and write artifacts::

    python -m gold_ea.cli --bars 2000 --out-dir artifacts

Run on a real CSV of XAUUSD OHLC data::

    python -m gold_ea.cli --csv data/xauusd_h1.csv --out-dir artifacts
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .backtest import BacktestConfig, run_backtest
from .data import generate_synthetic_gold, load_csv
from .report import save_equity_chart, save_metrics_json, save_trades_csv
from .strategy import StrategyConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gold Trend Breakout EA backtester")
    src = p.add_argument_group("data")
    src.add_argument("--csv", help="Path to OHLC CSV (default: synthetic data)")
    src.add_argument("--bars", type=int, default=1500,
                     help="Synthetic bars to generate (ignored with --csv)")
    src.add_argument("--seed", type=int, default=42, help="Synthetic data seed")

    strat = p.add_argument_group("strategy")
    strat.add_argument("--breakout-period", type=int, default=20)
    strat.add_argument("--trend-period", type=int, default=100)
    strat.add_argument("--atr-period", type=int, default=14)
    strat.add_argument("--no-long", action="store_true", help="Disable long trades")
    strat.add_argument("--no-short", action="store_true", help="Disable short trades")

    risk = p.add_argument_group("risk")
    risk.add_argument("--initial-equity", type=float, default=10_000.0)
    risk.add_argument("--risk-per-trade", type=float, default=0.01)
    risk.add_argument("--sl-atr-mult", type=float, default=2.0)
    risk.add_argument("--tp-atr-mult", type=float, default=4.0)
    risk.add_argument("--trail-atr-mult", type=float, default=0.0)

    out = p.add_argument_group("output")
    out.add_argument("--out-dir", default="artifacts",
                     help="Directory for JSON/CSV/PNG artifacts")
    out.add_argument("--no-chart", action="store_true", help="Skip chart rendering")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.csv:
        df = load_csv(args.csv)
        source = f"CSV {args.csv} ({len(df)} bars)"
    else:
        df = generate_synthetic_gold(bars=args.bars, seed=args.seed)
        source = f"synthetic ({args.bars} bars, seed={args.seed})"

    config = BacktestConfig(
        initial_equity=args.initial_equity,
        risk_per_trade=args.risk_per_trade,
        sl_atr_mult=args.sl_atr_mult,
        tp_atr_mult=args.tp_atr_mult,
        trail_atr_mult=args.trail_atr_mult,
        strategy=StrategyConfig(
            breakout_period=args.breakout_period,
            trend_period=args.trend_period,
            atr_period=args.atr_period,
            allow_long=not args.no_long,
            allow_short=not args.no_short,
        ),
    )

    result = run_backtest(df, config)

    print(f"Data source         : {source}")
    print(result.summary())

    out_dir = Path(args.out_dir)
    save_metrics_json(result, str(out_dir / "metrics.json"))
    save_trades_csv(result, str(out_dir / "trades.csv"))
    if not args.no_chart:
        save_equity_chart(result, str(out_dir / "equity_curve.png"))

    print(f"\nArtifacts written to: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
