import sqlite3
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Candle Bias Meter", layout="wide")

DB_PATH = "patterns_log.db"

PAIRS = {
    "Major Forex": [
        "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X",
        "USDCAD=X", "AUDUSD=X", "NZDUSD=X",
    ],
    "Minor / Cross Forex": [
        "EURGBP=X", "EURJPY=X", "EURCHF=X", "EURAUD=X", "EURCAD=X", "EURNZD=X",
        "GBPJPY=X", "GBPCHF=X", "GBPAUD=X", "GBPCAD=X", "GBPNZD=X",
        "AUDJPY=X", "AUDNZD=X", "AUDCAD=X", "AUDCHF=X",
        "NZDJPY=X", "NZDCAD=X", "NZDCHF=X",
        "CADJPY=X", "CADCHF=X", "CHFJPY=X",
    ],
    "Exotic Forex": [
        "USDBRL=X", "USDMXN=X", "USDZAR=X", "USDTRY=X", "USDINR=X", "USDSGD=X",
        "USDHKD=X", "USDSEK=X", "USDNOK=X", "USDDKK=X", "USDPLN=X", "USDHUF=X",
    ],
    "Metals & Crypto": [
        "XAUUSD=X", "XAGUSD=X", "BTC-USD", "ETH-USD",
    ],
}

ALL_PAIRS = [p for group in PAIRS.values() for p in group]

# Yahoo Finance limits: 1m (~7d), 2m/5m/15m/30m (~60d), 1h (~180d+), 1d (full)
TIMEFRAME_MAP = {
    "1m": ("7d", "1m"),
    "2m": ("60d", "2m"),
    "3m": ("60d", "5m"),    # fallback interval for 3m resampling
    "5m": ("60d", "5m"),
    "15m": ("60d", "15m"),
    "30m": ("60d", "30m"),
    "1h": ("180d", "60m"),
    "4h": ("180d", "60m"),
    "1d": ("240d", "1d"),
}

st.markdown(
    """
    <style>
    @keyframes pulseGlow {
        0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.45); }
        70% { box-shadow: 0 0 0 12px rgba(16, 185, 129, 0); }
        100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    @keyframes slideUp {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .pulse-dot {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #10b981;
        margin-right: 8px;
        animation: pulseGlow 1.8s infinite;
    }
    .bias-card {
        animation: slideUp 0.4s ease-out;
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 14px;
        padding: 18px 20px;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.85), rgba(30, 41, 59, 0.75));
        color: #f8fafc;
        margin-bottom: 14px;
    }
    .bar-wrap {
        width: 100%;
        height: 18px;
        border-radius: 999px;
        overflow: hidden;
        display: flex;
        background: #1e293b;
        margin-top: 10px;
    }
    .bar-up {
        background: linear-gradient(90deg, #059669, #34d399);
        transition: width 0.6s ease;
    }
    .bar-down {
        background: linear-gradient(90deg, #f87171, #dc2626);
        transition: width 0.6s ease;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS patterns_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at TEXT NOT NULL,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            candle_time TEXT NOT NULL,
            pattern TEXT NOT NULL,
            matches INTEGER NOT NULL,
            up_rate REAL NOT NULL,
            down_rate REAL NOT NULL,
            bias TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def classify_candle(row: pd.Series) -> str:
    o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
    rng = max(h - l, 1e-9)
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    body_ratio = body / rng
    if body_ratio < 0.12:
        return "Doji"
    if lower_wick > body * 2.0 and upper_wick < body * 0.6:
        return "Hammer / Bull Pin" if c >= o else "Hanging Man"
    if upper_wick > body * 2.0 and lower_wick < body * 0.6:
        return "Shooting Star / Bear Pin" if c <= o else "Inverted Hammer"
    if c > o:
        return "Strong Bull" if body_ratio >= 0.65 else "Bull"
    return "Strong Bear" if body_ratio >= 0.65 else "Bear"


@st.cache_data(ttl=120, show_spinner=False)
def fetch_candles(symbol: str, timeframe: str) -> pd.DataFrame:
    period, interval = TIMEFRAME_MAP[timeframe]
    df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close"]].dropna().copy()
    if timeframe == "4h":
        df = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    elif timeframe == "3m":
        df = df.resample("3min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()

    if len(df) < 12:
        return pd.DataFrame()

    df["Pattern"] = [classify_candle(r) for _, r in df.iterrows()]
    df["NextDir"] = np.where(df["Close"].shift(-1) > df["Close"], "UP", "DOWN")
    return df


def analyze_symbol(symbol: str, timeframe: str) -> dict | None:
    df = fetch_candles(symbol, timeframe)
    if df.empty or len(df) < 8:
        return None

    closed = df.iloc[:-1].copy()
    history = closed.iloc[:-1].copy()
    latest_candle = closed.iloc[-1]
    latest_pattern = latest_candle["Pattern"]

    matches_df = history[history["Pattern"] == latest_pattern]
    matches = len(matches_df)

    if matches == 0:
        up_rate = 50.0
        down_rate = 50.0
        bias = "NEUTRAL"
    else:
        up_count = int((matches_df["NextDir"] == "UP").sum())
        up_rate = round((up_count / matches) * 100, 1)
        down_rate = round(100.0 - up_rate, 1)
        if up_rate > 52.0:
            bias = "UP"
        elif down_rate > 52.0:
            bias = "DOWN"
        else:
            bias = "NEUTRAL"

    actual_span_days = max(1, (closed.index[-1] - closed.index[0]).days)

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "candle_time": str(closed.index[-1]),
        "pattern": latest_pattern,
        "matches": matches,
        "up_rate": up_rate,
        "down_rate": down_rate,
        "bias": bias,
        "samples": len(history),
        "span_days": actual_span_days,
    }


def log_analysis(result: dict):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO patterns_log (
            logged_at, symbol, timeframe, candle_time, pattern, matches, up_rate, down_rate, bias
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            result["symbol"],
            result["timeframe"],
            result["candle_time"],
            result["pattern"],
            result["matches"],
            result["up_rate"],
            result["down_rate"],
            result["bias"],
        ),
    )
    conn.commit()
    conn.close()


init_db()

st.markdown(
    '<h2><span class="pulse-dot"></span>Candle Bias Meter</h2>',
    unsafe_allow_html=True,
)
st.caption("Closed-candle pattern lookup for your selected pair & timeframe (research only, not financial advice).")

with st.sidebar:
    st.header("Pair & Timeframe")
    category = st.selectbox("Market Group", list(PAIRS.keys()) + ["All Pairs", "Custom"])
    if category == "Custom":
        symbol = st.text_input("Yahoo Finance Ticker", value="EURUSD=X").strip()
    elif category == "All Pairs":
        default_idx = ALL_PAIRS.index("EURUSD=X") if "EURUSD=X" in ALL_PAIRS else 0
        symbol = st.selectbox("Select Pair", ALL_PAIRS, index=default_idx)
    else:
        symbol = st.selectbox("Select Pair", PAIRS[category])

    timeframe = st.selectbox(
        "Timeframe",
        ["1m", "2m", "3m", "5m", "15m", "30m", "1h", "4h", "1d"],
        index=6,
    )
    auto_log = st.checkbox("Auto-log on Analyse", value=True)

analyse_clicked = st.button("Analyse Selected Pair", type="primary", use_container_width=True)

if analyse_clicked or "last_result" not in st.session_state:
    with st.spinner(f"Scanning {symbol} ({timeframe})..."):
        res = analyze_symbol(symbol, timeframe)
        st.session_state["last_result"] = res
        if res and auto_log and analyse_clicked:
            log_analysis(res)
            st.toast(f"Logged {res['symbol']} [{res['timeframe']}] -> {res['bias']}")

res = st.session_state.get("last_result")
if res:
    if res["span_days"] < 150 and timeframe in {"1m", "2m", "3m", "5m", "15m", "30m"}:
        st.caption(
            f"Note: Yahoo Finance provides ~{res['span_days']} days of history for `{timeframe}` (6-month window is best on `1h`, `4h`, and `1d`)."
        )

    bias_color = "#34d399" if res["bias"] == "UP" else ("#f87171" if res["bias"] == "DOWN" else "#fbbf24")
    st.markdown(
        f"""
        <div class="bias-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <div style="font-size:13px; color:#94a3b8;">Selected Pair &amp; Timeframe</div>
                    <div style="font-size:22px; font-weight:700;">{res["symbol"]} · {res["timeframe"]}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:13px; color:#94a3b8;">Next Candle Bias</div>
                    <div style="font-size:24px; font-weight:800; color:{bias_color};">{res["bias"]}</div>
                </div>
            </div>
            <div style="margin-top:10px; font-size:14px; color:#cbd5e1;">
                Last Closed Candle: <b>{res["pattern"]}</b> ({res["candle_time"]}) · Matches: <b>{res["matches"]}</b> / {res["samples"]} candles
            </div>
            <div class="bar-wrap">
                <div class="bar-up" style="width:{res["up_rate"]}%;"></div>
                <div class="bar-down" style="width:{res["down_rate"]}%;"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:13px; margin-top:6px;">
                <span style="color:#34d399;">UP: {res["up_rate"]}%</span>
                <span style="color:#f87171;">DOWN: {res["down_rate"]}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.warning("No candle data returned for this pair/timeframe. Try another ticker or timeframe.")

st.subheader("Recent Logs (patterns_log.db)")
conn = sqlite3.connect(DB_PATH)
logs_df = pd.read_sql_query("SELECT * FROM patterns_log ORDER BY id DESC LIMIT 30", conn)
conn.close()
if not logs_df.empty:
    st.dataframe(logs_df, use_container_width=True)
else:
    st.caption("No entries logged yet.")
