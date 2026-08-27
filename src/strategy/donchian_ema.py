"""Donchian breakout + EMA trend filter strategy for backtrader.

Rules
-----
* Trend: fast EMA (50) vs slow EMA (200)
* Entry: close breakout beyond N-bar Donchian high/low in trend direction
* Optional: breakout candle must close in top/bottom X%% of its range
* Exit: ATR stop + R-multiple take profit
* Risk: fixed %% equity per trade, daily loss halt, max trades/day
* Explicitly NO martingale / grid / averaging into losers
"""

from __future__ import annotations

import backtrader as bt

from src.risk.manager import DailyRiskState, RiskConfig, size_position


class DonchianEMAStrategy(bt.Strategy):
    params = dict(
        ema_fast=50,
        ema_slow=200,
        donchian_period=20,
        close_confirm_pct=0.25,  # None/0 to disable
        atr_period=14,
        atr_stop_mult=2.0,
        reward_risk_ratio=2.0,
        risk_per_trade=0.01,
        max_daily_loss=0.03,
        max_trades_per_day=5,
        min_size=0.01,
        contract_size=1.0,
        printlog=False,
        # ISO date string; entries allowed on/after this date (warmup bars before it)
        allow_trade_from=None,
    )

    def __init__(self):
        self.ema_fast = bt.ind.EMA(self.data.close, period=self.p.ema_fast)
        self.ema_slow = bt.ind.EMA(self.data.close, period=self.p.ema_slow)
        self.atr = bt.ind.ATR(self.data, period=self.p.atr_period)

        # Donchian: prior N-bar high/low (exclude current bar to avoid lookahead)
        self.donchian_high = bt.ind.Highest(
            self.data.high(-1), period=self.p.donchian_period
        )
        self.donchian_low = bt.ind.Lowest(
            self.data.low(-1), period=self.p.donchian_period
        )

        self.order = None
        self.entry_price = None
        self.stop_price = None
        self.tp_price = None
        self.stop_order = None
        self.tp_order = None
        self.trade_direction = 0  # +1 long, -1 short

        self.risk_cfg = RiskConfig(
            risk_per_trade=self.p.risk_per_trade,
            max_daily_loss=self.p.max_daily_loss,
            max_trades_per_day=self.p.max_trades_per_day,
            min_size=self.p.min_size,
            contract_size=self.p.contract_size,
        )
        self.daily = DailyRiskState()

        # Diagnostics
        self.trade_count = 0
        self.wins = 0
        self.losses = 0
        self.gross_profit = 0.0
        self.gross_loss = 0.0
        self.skipped_reasons: dict[str, int] = {}
        self.equity_curve: list[tuple] = []

    def log(self, txt: str) -> None:
        if self.p.printlog:
            dt = self.data.datetime.datetime(0)
            print(f"{dt.isoformat()} {txt}")

    def _skip(self, reason: str) -> None:
        self.skipped_reasons[reason] = self.skipped_reasons.get(reason, 0) + 1

    def _candle_confirm(self, bullish: bool) -> bool:
        pct = self.p.close_confirm_pct
        if pct is None or pct <= 0:
            return True
        o = float(self.data.open[0])
        h = float(self.data.high[0])
        l = float(self.data.low[0])
        c = float(self.data.close[0])
        rng = h - l
        if rng <= 0:
            return False
        close_pos = (c - l) / rng
        if bullish:
            return close_pos >= (1.0 - pct)
        return close_pos <= pct

    def notify_order(self, order):
        if order.status in [order.Submitted, order.Accepted]:
            return

        if order.status == order.Completed:
            if order.isbuy():
                self.log(
                    f"BUY EXECUTED price={order.executed.price:.2f} "
                    f"size={order.executed.size:.4f} cost={order.executed.value:.2f}"
                )
            else:
                self.log(
                    f"SELL EXECUTED price={order.executed.price:.2f} "
                    f"size={order.executed.size:.4f} cost={order.executed.value:.2f}"
                )
            if self.order is not None and order.ref == self.order.ref:
                self.entry_price = float(order.executed.price)
                # Place bracket exits after fill
                self._place_exits()

        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            self.log(f"Order {order.getstatusname()}")

        if self.order is not None and order.ref == self.order.ref:
            self.order = None

        # Clear exit order refs when done
        if self.stop_order is not None and order.ref == self.stop_order.ref:
            self.stop_order = None
            if self.tp_order and self.tp_order.status in [
                self.tp_order.Accepted,
                self.tp_order.Submitted,
            ]:
                self.cancel(self.tp_order)
                self.tp_order = None
        if self.tp_order is not None and order.ref == self.tp_order.ref:
            self.tp_order = None
            if self.stop_order and self.stop_order.status in [
                self.stop_order.Accepted,
                self.stop_order.Submitted,
            ]:
                self.cancel(self.stop_order)
                self.stop_order = None

    def notify_trade(self, trade):
        if not trade.isclosed:
            return
        pnl = float(trade.pnlcomm)
        self.trade_count += 1
        self.daily.record_realized_pnl(pnl)
        if pnl >= 0:
            self.wins += 1
            self.gross_profit += pnl
        else:
            self.losses += 1
            self.gross_loss += abs(pnl)
        self.log(f"TRADE CLOSED pnl={pnl:.2f}")
        self.entry_price = None
        self.stop_price = None
        self.tp_price = None
        self.trade_direction = 0

    def _place_exits(self) -> None:
        if self.entry_price is None or not self.position:
            return
        size = abs(self.position.size)
        if self.trade_direction > 0:
            self.stop_order = self.sell(
                size=size,
                exectype=bt.Order.Stop,
                price=self.stop_price,
            )
            self.tp_order = self.sell(
                size=size,
                exectype=bt.Order.Limit,
                price=self.tp_price,
            )
        else:
            self.stop_order = self.buy(
                size=size,
                exectype=bt.Order.Stop,
                price=self.stop_price,
            )
            self.tp_order = self.buy(
                size=size,
                exectype=bt.Order.Limit,
                price=self.tp_price,
            )

    def next(self):
        dt = self.data.datetime.date(0)
        equity = float(self.broker.getvalue())
        self.daily.reset_if_new_day(dt, equity)

        # Force-flatten on final bar so open trades realize into stats
        if len(self.data) == self.data.buflen():
            if self.position and not self.order:
                if self.stop_order:
                    self.cancel(self.stop_order)
                    self.stop_order = None
                if self.tp_order:
                    self.cancel(self.tp_order)
                    self.tp_order = None
                self.close()
                return

        # Equity curve only during the tradeable window (post-warmup)
        tradeable = True
        if self.p.allow_trade_from:
            from datetime import date as _date

            cutoff = (
                self.p.allow_trade_from
                if isinstance(self.p.allow_trade_from, _date)
                else _date.fromisoformat(str(self.p.allow_trade_from)[:10])
            )
            tradeable = dt >= cutoff

        if tradeable:
            self.equity_curve.append((self.data.datetime.datetime(0), equity))

        # Update daily halt from equity drawdown
        if tradeable and self.daily.daily_loss_fraction(equity) >= self.p.max_daily_loss:
            self.daily.halted = True

        if self.order:
            return

        # Warmup
        min_bars = max(self.p.ema_slow, self.p.donchian_period, self.p.atr_period) + 2
        if len(self) < min_bars:
            return

        if not tradeable:
            return

        if self.position:
            return  # manage via bracket orders only — no averaging

        can, reason = self.daily.can_open(self.risk_cfg, equity)
        if not can:
            self._skip(reason)
            return

        close = float(self.data.close[0])
        atr = float(self.atr[0])
        if atr <= 0 or close <= 0:
            self._skip("invalid_atr_or_price")
            return

        uptrend = float(self.ema_fast[0]) > float(self.ema_slow[0])
        downtrend = float(self.ema_fast[0]) < float(self.ema_slow[0])
        dh = float(self.donchian_high[0])
        dl = float(self.donchian_low[0])

        long_breakout = close > dh
        short_breakout = close < dl

        go_long = uptrend and long_breakout and self._candle_confirm(True)
        go_short = downtrend and short_breakout and self._candle_confirm(False)

        if not go_long and not go_short:
            return

        if go_long and go_short:
            # Ambiguous — skip (should be rare)
            self._skip("ambiguous_signal")
            return

        if go_long:
            stop = close - self.p.atr_stop_mult * atr
            risk = close - stop
            if risk <= 0:
                self._skip("zero_risk")
                return
            tp = close + self.p.reward_risk_ratio * risk
            size = size_position(equity, close, stop, self.risk_cfg)
            # Cap size so notional does not exceed ~95% of equity (cash broker)
            max_affordable = (equity * 0.95) / close
            size = min(size, max_affordable)
            if size < self.p.min_size:
                self._skip("size_too_small")
                return
            self.stop_price = stop
            self.tp_price = tp
            self.trade_direction = 1
            self.daily.record_trade_open()
            self.order = self.buy(size=size)
            self.log(
                f"LONG signal close={close:.2f} stop={stop:.2f} tp={tp:.2f} size={size:.4f}"
            )

        elif go_short:
            stop = close + self.p.atr_stop_mult * atr
            risk = stop - close
            if risk <= 0:
                self._skip("zero_risk")
                return
            tp = close - self.p.reward_risk_ratio * risk
            size = size_position(equity, close, stop, self.risk_cfg)
            max_affordable = (equity * 0.95) / close
            size = min(size, max_affordable)
            if size < self.p.min_size:
                self._skip("size_too_small")
                return
            self.stop_price = stop
            self.tp_price = tp
            self.trade_direction = -1
            self.daily.record_trade_open()
            self.order = self.sell(size=size)
            self.log(
                f"SHORT signal close={close:.2f} stop={stop:.2f} tp={tp:.2f} size={size:.4f}"
            )

    def stop(self):
        self.log(
            f"Ended trades={self.trade_count} wins={self.wins} losses={self.losses}"
        )
