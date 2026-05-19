import sys
from datetime import datetime

import pandas as pd
import yfinance as yf

import config
from signals import Signal, build_signal


def fetch(ticker: str) -> pd.DataFrame | None:
    try:
        df = yf.download(
            ticker,
            period=config.LOOKBACK_PERIOD,
            interval=config.INTERVAL,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        print(f"  ! fetch failed for {ticker}: {exc}", file=sys.stderr)
        return None

    if df is None or df.empty:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(subset=["Close"])
    return df


def action_color(action: str) -> str:
    return {"BUY": "\033[92m", "SELL": "\033[91m", "HOLD": "\033[93m"}.get(action, "")


RESET = "\033[0m"
BOLD = "\033[1m"


def print_signal(s: Signal) -> None:
    color = action_color(s.action)
    risk = s.price - s.stop_loss
    reward = s.take_profit - s.price
    rr = reward / risk if risk > 0 else float("nan")

    print(f"{BOLD}{s.ticker:<6}{RESET}  ${s.price:>8.2f}   "
          f"{color}{s.action:<4}{RESET}  score={s.total_score:+d} "
          f"(trend {s.trend_score:+d} / mom {s.momentum_score:+d} / mr {s.mean_rev_score:+d})")
    print(f"        RSI {s.rsi:>5.1f}   MACD-hist {s.macd_hist:+.3f}   "
          f"ATR ${s.atr:.2f}   SMA{config.SMA_FAST}/{config.SMA_SLOW} "
          f"${s.sma_fast:.2f}/${s.sma_slow:.2f}")
    print(f"        suggested stop ${s.stop_loss:.2f}  target ${s.take_profit:.2f}  "
          f"R:R {rr:.1f}")
    for n in s.notes:
        print(f"          - {n}")
    print()


def summary_table(signals: list[Signal]) -> None:
    print(f"{BOLD}Summary{RESET}")
    print(f"  {'TICKER':<6} {'PRICE':>9} {'ACTION':<6} {'SCORE':>6}  STOP / TARGET")
    for s in sorted(signals, key=lambda x: -x.total_score):
        color = action_color(s.action)
        print(f"  {s.ticker:<6} ${s.price:>8.2f} "
              f"{color}{s.action:<6}{RESET} {s.total_score:>+6d}  "
              f"${s.stop_loss:.2f} / ${s.take_profit:.2f}")
    print()


def main(tickers: list[str]) -> int:
    print(f"{BOLD}Swing-trade signals{RESET}  "
          f"{datetime.now().strftime('%Y-%m-%d %H:%M')}  "
          f"(lookback={config.LOOKBACK_PERIOD}, interval={config.INTERVAL})\n")

    signals: list[Signal] = []
    for t in tickers:
        df = fetch(t)
        if df is None:
            print(f"{BOLD}{t}{RESET}  no data\n")
            continue
        sig = build_signal(t, df)
        if sig is None:
            print(f"{BOLD}{t}{RESET}  not enough history\n")
            continue
        signals.append(sig)
        print_signal(sig)

    if signals:
        summary_table(signals)

    print(f"{BOLD}Reminder:{RESET} these are mechanical signals, not advice. "
          f"Never risk more than {config.ACCOUNT_RISK_PCT}% of account per trade. "
          f"Position size = (account * risk%) / (entry - stop).")
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    tickers = [a.upper() for a in args] if args else config.TICKERS
    sys.exit(main(tickers))
