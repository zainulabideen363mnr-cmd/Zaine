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

TIMEFRAME_MAP = {
    "15m": ("60d", "15m"),   # Yahoo Finance limit for 15m is ~60d
    "1h": ("180d", "60m"),   # ~6 months
    "4h": ("180d", "60m"),   # resampled to 4h
    "1d": ("240d", "1d"),    # ~6+ months trading days
}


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


@st.cache_data(ttl=300, show_spinner=False)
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

    if len(df) < 15:
        return pd.DataFrame()

    df["Pattern"] = [classify_candle(r) for _, r in df.iterrows()]
    df["NextDir"] = np.where(df["Close"].shift(-1) > df["Close"], "UP", "DOWN")
    return df


def analyze_symbol(symbol: str, timeframe: str) -> dict | None:
    df = fetch_candles(symbol, timeframe)
    if df.empty or len(df) < 10:
        return None

    # Use last closed candle (exclude incomplete tail if needed)
    closed = df.iloc[:-1].copy()
    history = closed.iloc[:-1].copy()  # only candles that have a known next candle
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

    # Simple guess baseline across entire 6-month history
    base_up = float((history["NextDir"] == "UP").mean() * 100) if len(history) else 50.0

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "candle_time": str(closed.index[-1]),
        "pattern": latest_pattern,
        "matches": matches,
        "up_rate": up_rate,
        "down_rate": down_rate,
        "bias": bias,
        "simple_guess_up_rate": round(base_up, 1),
        "samples": len(history),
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

st.title("Candle Bias Meter — 6-Month Pattern Backtester")
st.caption("Closed-candle pattern lookup against ~6 months of historical data (educational/research use only, not financial advice).")

with st.sidebar:
    st.header("Controls")
    category = st.selectbox("Category", list(PAIRS.keys()) + ["All Pairs", "Custom"])
    if category == "Custom":
        symbol = st.text_input("Yahoo Finance Ticker", value="AUDNZD=X").strip()
    elif category == "All Pairs":
        symbol = st.selectbox("Symbol", ALL_PAIRS, index=ALL_PAIRS.index("AUDNZD=X") if "AUDNZD=X" in ALL_PAIRS else 0)
    else:
        symbol = st.selectbox("Symbol", PAIRS[category])

    timeframe = st.selectbox("Timeframe", ["15m", "1h", "4h", "1d"], index=1)
    auto_log = st.checkbox("Auto-log on Analyse", value=True)

col1, col2 = st.columns([1, 1])
run_single = col1.button("Analyse now", type="primary", use_container_width=True)
run_batch = col2.button("Run 6-Month Batch Test", use_container_width=True)

if run_single or "last_result" not in st.session_state:
    with st.spinner(f"Analyzing {symbol} ({timeframe})..."):
        res = analyze_symbol(symbol, timeframe)
        st.session_state["last_result"] = res
        if res and auto_log and run_single:
            log_analysis(res)

res = st.session_state.get("last_result")
if res:
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Symbol", res["symbol"])
    m2.metric("Closed Pattern", res["pattern"])
    m3.metric("6M Matches", res["matches"])
    m4.metric("Next UP %", f"{res['up_rate']}%")
    m5.metric("Simple Guess (UP)", f"{res['simple_guess_up_rate']}%")

    st.info(
        f"Closed candle: `{res['candle_time']}` | Bias: **{res['bias']}** "
        f"(UP: {res['up_rate']}% / DOWN: {res['down_rate']}%) across {res['samples']} historical samples."
    )
else:
    st.warning("No candle data returned for this symbol/timeframe. Try another ticker or timeframe.")

if run_batch:
    targets = ALL_PAIRS if category == "All Pairs" else (PAIRS.get(category, [symbol]))
    rows = []
    progress = st.progress(0)
    for idx, sym in enumerate(targets):
        r = analyze_symbol(sym, timeframe)
        if r:
            rows.append(r)
        progress.progress((idx + 1) / len(targets))

    if rows:
        st.subheader(f"Batch 6-Month Results ({timeframe})")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

st.subheader("Logged Patterns (patterns_log.db)")
conn = sqlite3.connect(DB_PATH)
logs_df = pd.read_sql_query("SELECT * FROM patterns_log ORDER BY id DESC LIMIT 50", conn)
conn.close()
if not logs_df.empty:
    st.dataframe(logs_df, use_container_width=True)
else:
    st.caption("No entries logged yet.")
