"""Load YAML config and merge CLI overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config at {path}")
    return cfg


def strategy_params_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    s = cfg.get("strategy", {})
    r = cfg.get("risk", {})
    b = cfg.get("backtest", {})
    params = {
        "ema_fast": s.get("ema_fast", 50),
        "ema_slow": s.get("ema_slow", 200),
        "donchian_period": s.get("donchian_period", 20),
        "close_confirm_pct": s.get("close_confirm_pct", 0.25),
        "atr_period": s.get("atr_period", 14),
        "atr_stop_mult": s.get("atr_stop_mult", 2.0),
        "reward_risk_ratio": s.get("reward_risk_ratio", 2.0),
        "risk_per_trade": r.get("risk_per_trade", 0.01),
        "max_daily_loss": r.get("max_daily_loss", 0.03),
        "max_trades_per_day": r.get("max_trades_per_day", 5),
        "min_size": r.get("min_size", 0.01),
        "contract_size": r.get("contract_size", 1.0),
        "printlog": b.get("printlog", False),
    }
    if params["close_confirm_pct"] in ("null", "None", ""):
        params["close_confirm_pct"] = None
    return params
