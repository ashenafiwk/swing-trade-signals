from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from streamlit_autorefresh import st_autorefresh

import config
from data import fetch
from signals import Signal, build_signal, enriched_frame

st.set_page_config(
    page_title="Swing Trade Signals",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon=":chart_with_upwards_trend:",
)


@st.cache_data(ttl=60, show_spinner=False)
def cached_fetch(ticker: str, period: str, interval: str):
    return fetch(ticker, period, interval)


@st.cache_data(ttl=300, show_spinner=False)
def cached_news(ticker: str) -> list[dict]:
    try:
        raw = yf.Ticker(ticker).news or []
    except Exception:
        return []
    items = []
    for n in raw:
        c = n.get("content") or {}
        link_obj = c.get("canonicalUrl") or c.get("clickThroughUrl") or {}
        items.append({
            "ticker": ticker,
            "title": c.get("title", ""),
            "url": link_obj.get("url"),
            "provider": (c.get("provider") or {}).get("displayName", ""),
            "pubDate": c.get("pubDate", ""),
        })
    return items


def render_news_panel(tickers: list[str], limit: int = 25) -> None:
    st.markdown("### Breaking news")
    if not tickers:
        st.caption("Select tickers to see news.")
        return

    all_items: list[dict] = []
    seen_titles: set[str] = set()
    for t in tickers:
        for n in cached_news(t):
            title = n["title"]
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)
            all_items.append(n)

    all_items.sort(key=lambda x: x.get("pubDate") or "", reverse=True)
    if not all_items:
        st.caption("No news available.")
        return

    now = datetime.now(timezone.utc)
    for n in all_items[:limit]:
        when = ""
        pub = n.get("pubDate") or ""
        try:
            dt = datetime.fromisoformat(pub.replace("Z", "+00:00"))
            delta = now - dt
            mins = int(delta.total_seconds() // 60)
            if mins < 60:
                when = f"{mins}m ago"
            elif mins < 24 * 60:
                when = f"{mins // 60}h ago"
            else:
                when = f"{mins // 1440}d ago"
        except Exception:
            when = pub[:16]

        title = n["title"]
        url = n.get("url")
        if url:
            st.markdown(f"**[{title}]({url})**")
        else:
            st.markdown(f"**{title}**")
        st.caption(f"`{n['ticker']}` · {n.get('provider','')} · {when}")
        st.markdown(
            "<hr style='margin:6px 0;border:0;border-top:1px solid #333'/>",
            unsafe_allow_html=True,
        )


ACTION_COLORS = {
    "BUY":  "#1f8b4c",
    "SELL": "#c73e3a",
    "HOLD": "#b58900",
}


def signal_chart(ticker: str, df: pd.DataFrame) -> go.Figure:
    e = enriched_frame(df).dropna()

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.62, 0.19, 0.19],
        vertical_spacing=0.03,
        subplot_titles=("Price", "RSI", "MACD"),
    )

    fig.add_trace(
        go.Candlestick(
            x=e.index, open=e["Open"], high=e["High"], low=e["Low"], close=e["Close"],
            name="Price", showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=e.index, y=e["bb_upper"], line=dict(color="rgba(160,160,160,0.5)", width=1, dash="dot"),
                   name="BB upper", showlegend=False),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=e.index, y=e["bb_lower"], line=dict(color="rgba(160,160,160,0.5)", width=1, dash="dot"),
                   name="BB lower", showlegend=False,
                   fill="tonexty", fillcolor="rgba(128,128,128,0.06)"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=e.index, y=e["sma_fast"], line=dict(color="#ff7f0e", width=1.3),
                   name=f"SMA{config.SMA_FAST}"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=e.index, y=e["sma_slow"], line=dict(color="#1f77b4", width=1.3),
                   name=f"SMA{config.SMA_SLOW}"),
        row=1, col=1,
    )

    fig.add_trace(
        go.Scatter(x=e.index, y=e["rsi"], line=dict(color="#9467bd"), name="RSI", showlegend=False),
        row=2, col=1,
    )
    fig.add_hline(y=config.RSI_OVERBOUGHT, line=dict(color="rgba(199,62,58,0.6)", dash="dash"), row=2, col=1)
    fig.add_hline(y=config.RSI_OVERSOLD, line=dict(color="rgba(31,139,76,0.6)", dash="dash"), row=2, col=1)

    bar_colors = ["#1f8b4c" if v >= 0 else "#c73e3a" for v in e["macd_hist"]]
    fig.add_trace(
        go.Bar(x=e.index, y=e["macd_hist"], marker_color=bar_colors, name="MACD hist", showlegend=False),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=e.index, y=e["macd"], line=dict(color="#1f77b4", width=1), name="MACD", showlegend=False),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=e.index, y=e["macd_signal"], line=dict(color="#ff7f0e", width=1),
                   name="Signal", showlegend=False),
        row=3, col=1,
    )

    fig.update_layout(
        height=620,
        margin=dict(l=20, r=20, t=40, b=20),
        showlegend=True,
        legend=dict(orientation="h", y=1.04, x=0),
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
    )
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    return fig


def color_action_cell(val):
    color = ACTION_COLORS.get(val, "#444")
    return f"background-color: {color}; color: white; font-weight: 600"


def render_summary_table(signals: list[Signal]) -> None:
    rows = []
    for s in sorted(signals, key=lambda x: -x.total_score):
        rows.append({
            "Ticker": s.ticker,
            "Price": s.price,
            "Action": s.action,
            "Score": s.total_score,
            "Trend": s.trend_score,
            "Momentum": s.momentum_score,
            "MeanRev": s.mean_rev_score,
            "RSI": s.rsi,
            "MACD hist": s.macd_hist,
            "ATR": s.atr,
            "Stop": s.stop_loss,
            "Target": s.take_profit,
        })
    df = pd.DataFrame(rows)

    styled = (
        df.style
        .map(color_action_cell, subset=["Action"])
        .format({
            "Price": "${:.2f}",
            "RSI": "{:.1f}",
            "MACD hist": "{:+.3f}",
            "ATR": "${:.2f}",
            "Stop": "${:.2f}",
            "Target": "${:.2f}",
            "Score": "{:+d}",
            "Trend": "{:+d}",
            "Momentum": "{:+d}",
            "MeanRev": "{:+d}",
        })
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)


def render_live_view(tickers: list[str], refresh_seconds: int) -> None:
    st_autorefresh(interval=refresh_seconds * 1000, key="live_refresh")

    header_col1, header_col2 = st.columns([3, 1])
    with header_col1:
        st.markdown("## Live Signals")
    with header_col2:
        st.markdown(
            f"<div style='text-align:right;color:#888;padding-top:18px'>"
            f"updated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · "
            f"auto-refresh every {refresh_seconds}s</div>",
            unsafe_allow_html=True,
        )

    if not tickers:
        st.info("Select at least one ticker in the sidebar.")
        return

    main_col, news_col = st.columns([4, 1])

    with main_col:
        signals: list[Signal] = []
        data_map: dict[str, pd.DataFrame] = {}
        failed: list[str] = []

        progress = st.progress(0.0, text="Fetching data...")
        for i, ticker in enumerate(tickers):
            df = cached_fetch(ticker, config.LOOKBACK_PERIOD, config.INTERVAL)
            if df is None:
                failed.append(ticker)
            else:
                sig = build_signal(ticker, df)
                if sig is not None:
                    signals.append(sig)
                    data_map[ticker] = df
                else:
                    failed.append(ticker)
            progress.progress((i + 1) / len(tickers), text=f"Loaded {ticker}")
        progress.empty()

        if failed:
            st.warning(f"No data for: {', '.join(failed)}")

        if not signals:
            st.error("No usable signals. Check ticker symbols and network.")
        else:
            n_buy = sum(1 for s in signals if s.action == "BUY")
            n_sell = sum(1 for s in signals if s.action == "SELL")
            n_hold = sum(1 for s in signals if s.action == "HOLD")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("BUY signals", n_buy)
            c2.metric("SELL signals", n_sell)
            c3.metric("HOLD", n_hold)
            c4.metric("Tickers", len(signals))

            st.markdown("### Summary")
            render_summary_table(signals)

            st.markdown("### Detailed views")
            tabs = st.tabs([f"{s.ticker} {s.action}" for s in signals])
            for tab, s in zip(tabs, signals):
                with tab:
                    col_chart, col_info = st.columns([3, 1])
                    with col_chart:
                        fig = signal_chart(s.ticker, data_map[s.ticker])
                        st.plotly_chart(fig, use_container_width=True, key=f"chart_{s.ticker}")
                    with col_info:
                        color = ACTION_COLORS[s.action]
                        st.markdown(
                            f"<div style='background:{color};color:white;padding:10px;border-radius:6px;"
                            f"text-align:center;font-size:22px;font-weight:700'>"
                            f"{s.action}</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(f"### ${s.price:.2f}")
                        st.caption(f"score {s.total_score:+d}  "
                                   f"(trend {s.trend_score:+d} · mom {s.momentum_score:+d} · mr {s.mean_rev_score:+d})")

                        st.markdown("**Levels**")
                        st.markdown(f"- Stop: `${s.stop_loss:.2f}` ({(s.stop_loss/s.price-1)*100:+.1f}%)")
                        st.markdown(f"- Target: `${s.take_profit:.2f}` ({(s.take_profit/s.price-1)*100:+.1f}%)")
                        st.markdown(f"- ATR: `${s.atr:.2f}`")

                        st.markdown("**Indicators**")
                        st.markdown(f"- RSI: `{s.rsi:.1f}`")
                        st.markdown(f"- MACD hist: `{s.macd_hist:+.3f}`")
                        st.markdown(f"- SMA{config.SMA_FAST}: `${s.sma_fast:.2f}`")
                        st.markdown(f"- SMA{config.SMA_SLOW}: `${s.sma_slow:.2f}`")

                        st.markdown("**Notes**")
                        for note in s.notes:
                            st.markdown(f"- {note}")

    with news_col:
        render_news_panel(tickers)


st.sidebar.title("Settings")

extra_universe = ["TSLA", "NVDA", "AAPL", "AMD", "SPY", "QQQ", "MSFT", "AMZN", "GOOGL", "META", "PLTR", "RIVN"]
universe = list(dict.fromkeys(config.TICKERS + extra_universe))
selected_tickers = st.sidebar.multiselect(
    "Tickers",
    options=universe,
    default=config.TICKERS,
)
extra = st.sidebar.text_input("Add custom tickers (comma separated)", value="")
if extra.strip():
    for t in extra.split(","):
        t = t.strip().upper()
        if t and t not in selected_tickers:
            selected_tickers.append(t)

st.sidebar.markdown("---")

refresh = st.sidebar.slider("Auto-refresh every (seconds)", 30, 600, 60, step=30)
if st.sidebar.button("Refresh now"):
    cached_fetch.clear()
    st.rerun()
render_live_view(selected_tickers, refresh)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data: yfinance (15-min delayed during market hours). "
    "Signals are mechanical, not investment advice."
)
