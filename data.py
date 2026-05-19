import sys

import pandas as pd
import yfinance as yf

import config


def fetch(ticker: str, period: str | None = None, interval: str | None = None) -> pd.DataFrame | None:
    period = period or config.LOOKBACK_PERIOD
    interval = interval or config.INTERVAL
    try:
        df = yf.download(
            ticker,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        print(f"fetch failed for {ticker}: {exc}", file=sys.stderr)
        return None

    if df is None or df.empty:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(subset=["Close"])
    return df
