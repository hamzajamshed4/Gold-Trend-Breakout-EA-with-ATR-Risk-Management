#!/usr/bin/env python3
"""Walk-forward optimize/validate the Donchian+EMA strategy."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtest.metrics import format_report
from src.backtest.walk_forward import walk_forward
from src.config import load_config, strategy_params_from_config
from src.data.fetch import fetch_xauusd


def main() -> int:
    parser = argparse.ArgumentParser(description="Walk-forward test for XAUUSD bot")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    bt_cfg = cfg["backtest"]
    wf_cfg = cfg["walk_forward"]
    rep_cfg = cfg.get("reporting", {})

    df = fetch_xauusd(
        symbol=data_cfg.get("symbol", "GC=F"),
        start=data_cfg.get("start", "2019-01-01"),
        end=data_cfg.get("end"),
        interval=data_cfg.get("interval", "1d"),
        cache_path=data_cfg.get("cache_path", "data/GC_F_daily.csv"),
        force_download=args.force_download,
    )

    base_params = strategy_params_from_config(cfg)
    # Remove keys that are optimized from being "fixed" only — grid overlays them
    param_grid = dict(wf_cfg.get("param_grid", {}))
    # YAML nulls already become None

    result = walk_forward(
        df,
        base_params=base_params,
        param_grid=param_grid,
        train_years=float(wf_cfg.get("train_years", 2)),
        test_years=float(wf_cfg.get("test_years", 1)),
        initial_cash=float(bt_cfg.get("initial_cash", 100_000)),
        commission=float(bt_cfg.get("commission", 0.0002)),
        half_spread=float(bt_cfg.get("half_spread", 0.40)),
        slippage=float(bt_cfg.get("slippage", 0.10)),
        win_rate_bug_threshold=float(rep_cfg.get("win_rate_bug_threshold", 0.90)),
    )

    rows = result.summary_rows()
    print("=== Walk-Forward Summary (out-of-sample per fold) ===")
    for row in rows:
        print(
            f"Fold {row['fold']}: test {row['test']} | "
            f"params={row['params']} | "
            f"train Sharpe={row['train_sharpe']:.3f} ret={row['train_return_pct']:.2f}% | "
            f"TEST Sharpe={row['test_sharpe']:.3f} ret={row['test_return_pct']:.2f}% "
            f"PF={row['test_profit_factor']:.3f} WR={row['test_win_rate']:.1%} "
            f"trades={row['test_trades']} MDD={row['test_max_dd_pct']:.2f}% "
            f"flagged={row['test_flagged']}"
        )
        # Also print full test report
        fold = result.folds[row["fold"]]
        print(format_report(fold.test_report, title=f"OOS Fold {row['fold']}"))
        print()

    out_dir = Path(rep_cfg.get("results_dir", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    serializable = []
    for f in result.folds:
        serializable.append(
            {
                "fold_id": f.fold_id,
                "train_start": f.train_start,
                "train_end": f.train_end,
                "test_start": f.test_start,
                "test_end": f.test_end,
                "best_params": f.best_params,
                "train": f.train_report.to_dict(),
                "test": f.test_report.to_dict(),
            }
        )
    out_path = out_dir / "walk_forward.json"
    out_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    logging.info("Wrote %s (%d folds)", out_path, len(serializable))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
