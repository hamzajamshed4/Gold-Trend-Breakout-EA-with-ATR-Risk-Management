#!/usr/bin/env python3
"""Run a full-period backtest on cached / downloaded gold data."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Ensure project root on path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtest.engine import run_backtest
from src.backtest.metrics import format_report
from src.config import load_config, strategy_params_from_config
from src.data.fetch import fetch_xauusd


def main() -> int:
    parser = argparse.ArgumentParser(description="XAUUSD Donchian+EMA backtest")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--printlog", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    bt_cfg = cfg["backtest"]
    rep_cfg = cfg.get("reporting", {})

    df = fetch_xauusd(
        symbol=data_cfg.get("symbol", "GC=F"),
        start=data_cfg.get("start", "2019-01-01"),
        end=data_cfg.get("end"),
        interval=data_cfg.get("interval", "1d"),
        cache_path=data_cfg.get("cache_path", "data/GC_F_daily.csv"),
        force_download=args.force_download,
    )
    logging.info(
        "Data: %d bars from %s to %s (source=Yahoo Finance %s)",
        len(df),
        df.index.min().date(),
        df.index.max().date(),
        data_cfg.get("symbol", "GC=F"),
    )

    params = strategy_params_from_config(cfg)
    if args.printlog:
        params["printlog"] = True

    report, _, strat = run_backtest(
        df,
        strategy_params=params,
        initial_cash=float(bt_cfg.get("initial_cash", 100_000)),
        commission=float(bt_cfg.get("commission", 0.0002)),
        half_spread=float(bt_cfg.get("half_spread", 0.40)),
        slippage=float(bt_cfg.get("slippage", 0.10)),
        win_rate_bug_threshold=float(rep_cfg.get("win_rate_bug_threshold", 0.90)),
    )

    text = format_report(report, title="Full-Period Backtest (GC=F / XAUUSD proxy)")
    print(text)
    print(f"\nSkipped signals: {getattr(strat, 'skipped_reasons', {})}")

    out_dir = Path(rep_cfg.get("results_dir", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "full_backtest.json"
    out_txt = out_dir / "full_backtest.txt"
    out_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    out_txt.write_text(text + "\n", encoding="utf-8")
    logging.info("Wrote %s and %s", out_json, out_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
