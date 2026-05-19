from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from signals import enriched_frame, score_row


@dataclass
class Trade:
    ticker: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: float
    pnl: float
    pnl_pct: float
    exit_reason: str


@dataclass
class BacktestResult:
    ticker: str
    trades: list[Trade]
    equity_curve: pd.Series
    starting_cash: float
    ending_value: float

    @property
    def total_return_pct(self) -> float:
        return (self.ending_value / self.starting_cash - 1.0) * 100.0

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def n_wins(self) -> int:
        return sum(1 for t in self.trades if t.pnl > 0)

    @property
    def win_rate(self) -> float:
        return (self.n_wins / self.n_trades * 100.0) if self.n_trades else 0.0

    @property
    def avg_win(self) -> float:
        wins = [t.pnl for t in self.trades if t.pnl > 0]
        return float(np.mean(wins)) if wins else 0.0

    @property
    def avg_loss(self) -> float:
        losses = [t.pnl for t in self.trades if t.pnl < 0]
        return float(np.mean(losses)) if losses else 0.0

    @property
    def max_drawdown_pct(self) -> float:
        eq = self.equity_curve
        if eq.empty:
            return 0.0
        peak = eq.cummax()
        dd = (eq - peak) / peak * 100.0
        return float(dd.min())

    @property
    def buy_hold_return_pct(self) -> float:
        if self.equity_curve.empty:
            return 0.0
        return 0.0


def backtest_ticker(
    ticker: str,
    df: pd.DataFrame,
    starting_cash: float = 10_000.0,
    risk_pct: float = 0.01,
) -> BacktestResult | None:
    if df is None or df.empty:
        return None

    e = enriched_frame(df)
    min_idx = max(config.SMA_SLOW, config.MACD_SLOW, config.BB_PERIOD, config.ATR_PERIOD) + 1
    if len(e) <= min_idx:
        return None

    cash = starting_cash
    position = 0.0
    entry_price = 0.0
    entry_date: pd.Timestamp | None = None
    stop = 0.0
    target = 0.0

    trades: list[Trade] = []
    equity = []
    dates = []

    for i in range(len(e)):
        bar = e.iloc[i]
        date = e.index[i]

        if i < min_idx:
            equity.append(cash)
            dates.append(date)
            continue

        sig = score_row(e, i, ticker)

        if position > 0:
            exit_price: float | None = None
            exit_reason = ""
            if bar["Low"] <= stop:
                exit_price = stop
                exit_reason = "stop"
            elif bar["High"] >= target:
                exit_price = target
                exit_reason = "target"
            elif sig is not None and sig.action == "SELL":
                exit_price = float(bar["Close"])
                exit_reason = "signal"

            if exit_price is not None:
                proceeds = position * exit_price
                pnl = position * (exit_price - entry_price)
                pnl_pct = (exit_price / entry_price - 1.0) * 100.0
                trades.append(Trade(
                    ticker=ticker,
                    entry_date=entry_date,  # type: ignore[arg-type]
                    exit_date=date,
                    entry_price=entry_price,
                    exit_price=exit_price,
                    shares=position,
                    pnl=pnl,
                    pnl_pct=pnl_pct,
                    exit_reason=exit_reason,
                ))
                cash += proceeds
                position = 0.0

        if position == 0 and sig is not None and sig.action == "BUY":
            risk_per_share = float(bar["Close"]) - sig.stop_loss
            if risk_per_share > 0:
                risk_dollars = cash * risk_pct
                shares = risk_dollars / risk_per_share
                cost = shares * float(bar["Close"])
                if cost > cash * 0.95:
                    shares = (cash * 0.95) / float(bar["Close"])
                    cost = shares * float(bar["Close"])
                if shares > 0 and cost > 0:
                    cash -= cost
                    position = shares
                    entry_price = float(bar["Close"])
                    entry_date = date
                    stop = sig.stop_loss
                    target = sig.take_profit

        equity.append(cash + position * float(bar["Close"]))
        dates.append(date)

    if position > 0:
        last_close = float(e.iloc[-1]["Close"])
        proceeds = position * last_close
        pnl = position * (last_close - entry_price)
        pnl_pct = (last_close / entry_price - 1.0) * 100.0
        trades.append(Trade(
            ticker=ticker,
            entry_date=entry_date,  # type: ignore[arg-type]
            exit_date=e.index[-1],
            entry_price=entry_price,
            exit_price=last_close,
            shares=position,
            pnl=pnl,
            pnl_pct=pnl_pct,
            exit_reason="end",
        ))
        cash += proceeds
        position = 0.0

    equity_curve = pd.Series(equity, index=dates, dtype=float)
    return BacktestResult(
        ticker=ticker,
        trades=trades,
        equity_curve=equity_curve,
        starting_cash=starting_cash,
        ending_value=float(cash),
    )


def buy_and_hold_return_pct(df: pd.DataFrame) -> float:
    if df is None or df.empty or len(df) < 2:
        return 0.0
    return float(df["Close"].iloc[-1] / df["Close"].iloc[0] - 1.0) * 100.0
