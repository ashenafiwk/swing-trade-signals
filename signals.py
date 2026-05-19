from dataclasses import dataclass
from typing import Literal

import pandas as pd

import config
from indicators import sma, rsi, macd, atr, bollinger

Action = Literal["BUY", "SELL", "HOLD"]


@dataclass
class Signal:
    ticker: str
    price: float
    sma_fast: float
    sma_slow: float
    rsi: float
    macd_hist: float
    macd_hist_prev: float
    atr: float
    bb_lower: float
    bb_upper: float
    trend_score: int
    momentum_score: int
    mean_rev_score: int
    total_score: int
    action: Action
    stop_loss: float
    take_profit: float
    notes: list[str]


def enriched_frame(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"]
    high = df["High"]
    low = df["Low"]

    out = df.copy()
    out["sma_fast"] = sma(close, config.SMA_FAST)
    out["sma_slow"] = sma(close, config.SMA_SLOW)
    out["rsi"] = rsi(close, config.RSI_PERIOD)
    macd_line, signal_line, hist = macd(
        close, config.MACD_FAST, config.MACD_SLOW, config.MACD_SIGNAL
    )
    out["macd"] = macd_line
    out["macd_signal"] = signal_line
    out["macd_hist"] = hist
    out["atr"] = atr(high, low, close, config.ATR_PERIOD)
    lower, mid, upper = bollinger(close, config.BB_PERIOD, config.BB_STD)
    out["bb_lower"] = lower
    out["bb_mid"] = mid
    out["bb_upper"] = upper
    return out


def score_row(enriched: pd.DataFrame, idx: int, ticker: str = "") -> Signal | None:
    if idx < 1 or idx >= len(enriched):
        return None

    last = enriched.iloc[idx]
    prev = enriched.iloc[idx - 1]

    required = ["sma_fast", "sma_slow", "rsi", "macd_hist", "atr", "bb_lower", "bb_upper"]
    if any(pd.isna(last[k]) for k in required):
        return None

    price = float(last["Close"])
    sma_f = float(last["sma_fast"])
    sma_s = float(last["sma_slow"])
    r = float(last["rsi"])
    mh = float(last["macd_hist"])
    mh_prev = float(prev["macd_hist"]) if not pd.isna(prev["macd_hist"]) else 0.0
    a = float(last["atr"])
    bb_l = float(last["bb_lower"])
    bb_u = float(last["bb_upper"])

    notes: list[str] = []

    trend = 0
    if price > sma_s:
        trend += 1
        notes.append(f"price>{config.SMA_SLOW}d SMA (uptrend)")
    else:
        trend -= 1
        notes.append(f"price<{config.SMA_SLOW}d SMA (downtrend)")
    if sma_f > sma_s:
        trend += 1
        notes.append(f"{config.SMA_FAST}d SMA > {config.SMA_SLOW}d SMA (bullish cross)")
    else:
        trend -= 1
        notes.append(f"{config.SMA_FAST}d SMA < {config.SMA_SLOW}d SMA (bearish cross)")

    momentum = 0
    if mh > 0 and mh > mh_prev:
        momentum += 2
        notes.append("MACD histogram positive and rising")
    elif mh > 0:
        momentum += 1
        notes.append("MACD histogram positive but fading")
    elif mh < 0 and mh < mh_prev:
        momentum -= 2
        notes.append("MACD histogram negative and falling")
    else:
        momentum -= 1
        notes.append("MACD histogram negative but improving")

    mean_rev = 0
    if r < config.RSI_OVERSOLD:
        mean_rev += 2
        notes.append(f"RSI {r:.0f} oversold")
    elif r > config.RSI_OVERBOUGHT:
        mean_rev -= 2
        notes.append(f"RSI {r:.0f} overbought")
    else:
        notes.append(f"RSI {r:.0f} neutral")

    if price <= bb_l:
        mean_rev += 1
        notes.append("at/below lower Bollinger band")
    elif price >= bb_u:
        mean_rev -= 1
        notes.append("at/above upper Bollinger band")

    total = trend + momentum + mean_rev

    if total >= 3:
        action: Action = "BUY"
    elif total <= -3:
        action = "SELL"
    else:
        action = "HOLD"

    stop = price - config.ATR_STOP_MULTIPLIER * a
    target = price + 2 * config.ATR_STOP_MULTIPLIER * a

    return Signal(
        ticker=ticker,
        price=price,
        sma_fast=sma_f,
        sma_slow=sma_s,
        rsi=r,
        macd_hist=mh,
        macd_hist_prev=mh_prev,
        atr=a,
        bb_lower=bb_l,
        bb_upper=bb_u,
        trend_score=trend,
        momentum_score=momentum,
        mean_rev_score=mean_rev,
        total_score=total,
        action=action,
        stop_loss=stop,
        take_profit=target,
        notes=notes,
    )


def build_signal(ticker: str, df: pd.DataFrame) -> Signal | None:
    if df is None or df.empty or len(df) < max(config.SMA_SLOW, config.MACD_SLOW) + 5:
        return None
    e = enriched_frame(df)
    return score_row(e, len(e) - 1, ticker)
