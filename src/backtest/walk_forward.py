"""Walk-forward optimization: train on one window, validate on the next unseen window.

Purpose: surface overfitting — in-sample winners that fail out-of-sample are not edge.
"""

from __future__ import annotations

import itertools
import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.metrics import PerformanceReport

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardFold:
    fold_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    best_params: dict[str, Any]
    train_report: PerformanceReport
    test_report: PerformanceReport


@dataclass
class WalkForwardResult:
    folds: list[WalkForwardFold] = field(default_factory=list)
    aggregate_test: Optional[PerformanceReport] = None

    def summary_rows(self) -> list[dict]:
        rows = []
        for f in self.folds:
            rows.append(
                {
                    "fold": f.fold_id,
                    "train": f"{f.train_start}→{f.train_end}",
                    "test": f"{f.test_start}→{f.test_end}",
                    "params": f.best_params,
                    "train_return_pct": f.train_report.total_return_pct,
                    "train_sharpe": f.train_report.sharpe_ratio,
                    "train_trades": f.train_report.total_trades,
                    "train_win_rate": f.train_report.win_rate,
                    "test_return_pct": f.test_report.total_return_pct,
                    "test_sharpe": f.test_report.sharpe_ratio,
                    "test_trades": f.test_report.total_trades,
                    "test_win_rate": f.test_report.win_rate,
                    "test_profit_factor": f.test_report.profit_factor,
                    "test_max_dd_pct": f.test_report.max_drawdown_pct,
                    "test_flagged": f.test_report.flagged_unrealistic_win_rate,
                }
            )
        return rows


def _expand_grid(param_grid: dict[str, list]) -> list[dict[str, Any]]:
    keys = list(param_grid.keys())
    vals = [param_grid[k] for k in keys]
    combos = []
    for prod in itertools.product(*vals):
        combos.append(dict(zip(keys, prod)))
    return combos


def _score(report: PerformanceReport) -> float:
    """Selection score for in-sample optimization.

    Prefer Sharpe with a trade-count floor; penalize flagged / empty runs.
    This is a selection heuristic, not a performance claim.
    """
    if report.flagged_unrealistic_win_rate:
        return -1e9
    if report.total_trades < 5:
        return -1e6 + report.total_trades
    # Soft penalty for extreme drawdowns during training
    return report.sharpe_ratio - 0.01 * max(0.0, report.max_drawdown_pct - 25.0)


def _slice(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df.loc[(df.index >= start) & (df.index < end)].copy()


def _slice_with_warmup(
    df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    warmup_bars: int,
) -> tuple[pd.DataFrame, str]:
    """Return data ending before ``end``, starting ``warmup_bars`` before ``start``.

    Returns (padded_df, allow_trade_from_iso).
    """
    # Find positional start among the full index
    idx = df.index
    in_window = idx[(idx >= start) & (idx < end)]
    if len(in_window) == 0:
        return df.iloc[0:0].copy(), str(start.date())

    first_pos = idx.get_indexer([in_window[0]])[0]
    warm_pos = max(0, first_pos - warmup_bars)
    last_pos = idx.get_indexer([in_window[-1]])[0]
    padded = df.iloc[warm_pos : last_pos + 1].copy()
    return padded, str(in_window[0].date())


def walk_forward(
    df: pd.DataFrame,
    base_params: dict[str, Any],
    param_grid: dict[str, list],
    train_years: float = 2.0,
    test_years: float = 1.0,
    initial_cash: float = 100_000.0,
    commission: float = 0.0002,
    half_spread: float = 0.40,
    slippage: float = 0.10,
    win_rate_bug_threshold: float = 0.90,
) -> WalkForwardResult:
    """Anchored rolling walk-forward over the dataframe index."""
    if df.empty:
        raise ValueError("Empty dataframe for walk-forward")

    df = df.sort_index()
    start = df.index.min()
    end = df.index.max()

    train_delta = pd.DateOffset(days=int(train_years * 365.25))
    test_delta = pd.DateOffset(days=int(test_years * 365.25))

    ema_slow = int(base_params.get("ema_slow", 200))
    donchian = int(base_params.get("donchian_period", 20))
    warmup_bars = max(ema_slow, donchian) + 5
    # After warmup padding, evaluation windows only need enough live bars
    min_train_live = 120
    min_test_live = 60

    folds: list[WalkForwardFold] = []
    fold_id = 0
    window_start = start

    combos = _expand_grid(param_grid)
    logger.info(
        "Walk-forward grid size: %d combinations (warmup_bars=%d)",
        len(combos),
        warmup_bars,
    )

    while True:
        train_start = window_start
        train_end = train_start + train_delta
        test_start = train_end
        test_end = test_start + test_delta

        if test_start >= end:
            break

        actual_test_end = min(test_end, end + pd.Timedelta(days=1))
        train_live = _slice(df, train_start, train_end)
        test_live = _slice(df, test_start, actual_test_end)

        if len(train_live) < min_train_live or len(test_live) < min_test_live:
            logger.info(
                "Stopping WF: insufficient live bars train=%d test=%d "
                "(need train>=%d test>=%d)",
                len(train_live),
                len(test_live),
                min_train_live,
                min_test_live,
            )
            break

        train_df, train_from = _slice_with_warmup(df, train_start, train_end, warmup_bars)
        test_df, test_from = _slice_with_warmup(
            df, test_start, actual_test_end, warmup_bars
        )

        best_params = None
        best_train_report = None
        best_score = -1e18

        for combo in combos:
            params = deepcopy(base_params)
            params.update(combo)
            if params.get("close_confirm_pct") in ("null", "None"):
                params["close_confirm_pct"] = None
            params["allow_trade_from"] = train_from
            try:
                report, _, _ = run_backtest(
                    train_df,
                    strategy_params=params,
                    initial_cash=initial_cash,
                    commission=commission,
                    half_spread=half_spread,
                    slippage=slippage,
                    win_rate_bug_threshold=win_rate_bug_threshold,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Train combo failed %s: %s", combo, exc)
                continue
            score = _score(report)
            if score > best_score:
                best_score = score
                best_params = params
                best_train_report = report

        if best_params is None or best_train_report is None:
            logger.warning("Fold %d: no valid train result", fold_id)
            window_start = window_start + test_delta
            fold_id += 1
            continue

        oos_params = deepcopy(best_params)
        oos_params["allow_trade_from"] = test_from
        test_report, _, _ = run_backtest(
            test_df,
            strategy_params=oos_params,
            initial_cash=initial_cash,
            commission=commission,
            half_spread=half_spread,
            slippage=slippage,
            win_rate_bug_threshold=win_rate_bug_threshold,
        )

        fold = WalkForwardFold(
            fold_id=fold_id,
            train_start=train_from,
            train_end=str(train_live.index.max().date()),
            test_start=test_from,
            test_end=str(test_live.index.max().date()),
            best_params={k: best_params[k] for k in param_grid.keys()},
            train_report=best_train_report,
            test_report=test_report,
        )
        folds.append(fold)
        logger.info(
            "Fold %d train Sharpe=%.3f test Sharpe=%.3f test trades=%d",
            fold_id,
            best_train_report.sharpe_ratio,
            test_report.sharpe_ratio,
            test_report.total_trades,
        )

        window_start = window_start + test_delta
        fold_id += 1

    return WalkForwardResult(folds=folds)
