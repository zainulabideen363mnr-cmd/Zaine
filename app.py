import datetime
from datetime import timedelta
import sqlite3
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from ta.momentum import RSIIndicator

# Page Setup
st.set_page_config(page_title="Candle Bias Meter", layout="wide")


@st.cache_data(ttl=600)
def fetch_pair_data(
    ticker: str, tf_val: str, max_days: int = 180
) -> pd.DataFrame:
  end = datetime.datetime.now(datetime.timezone.utc)
  start = end - timedelta(days=max_days)
  df = yf.download(
      ticker, start=start, end=end, interval=tf_val, progress=False
  )
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  return df


def categorize_candle(row):
  body = abs(row["Close"] - row["Open"])
  total = row["High"] - row["Low"]
  upper_wick = row["High"] - max(row["Close"], row["Open"])
  lower_wick = min(row["Close"], row["Open"]) - row["Low"]

  if (total == 0) or (body / total < 0.1):
    return "Doji"
  elif body / total > 0.6:
    if row["Close"] > row["Open"]:
      return "Bullish Marubozu"
    else:
      return "Bearish Marubozu"
  elif row["Close"] > row["Open"]:
    if lower_wick > 2 * body:
      return "Hammer"
    if upper_wick > body:
      return "Shooting Star"
    return "Bullish"
  else:
    if upper_wick > 2 * body:
      return "Inverted Hammer"
    if lower_wick > body:
      return "Hanging Man"
    return "Bearish"


PAIRS = {
    "Majors": {
        "EUR/USD": "EURUSD=X",
        "GBP/USD": "GBPUSD=X",
        "USD/JPY": "USDJPY=X",
        "USD/CHF": "USDCHF=X",
        "AUD/USD": "AUDUSD=X",
        "NZD/USD": "NZDUSD=X",
        "USD/CAD": "USDCAD=X",
    },
    "Minors / Crosses": {
        "EUR/GBP": "EURGBP=X",
        "EUR/JPY": "EURJPY=X",
        "GBP/JPY": "GBPJPY=X",
        "AUD/JPY": "AUDJPY=X",
        "EUR/AUD": "EURAUD=X",
        "GBP/CAD": "GBPCAD=X",
    },
    "Exotics & Metals/Crypto": {
        "USD/MXN": "USDMXN=X",
        "USD/SGD": "USDSGD=X",
        "USD/ZAR": "USDZAR=X",
        "EUR/TRY": "EURTRY=X",
        "GOLD (XAU/USD)": "GC=F",
        "SILVER (XSI)": "SI=F",
        "BITCOIN": "BTC-USD",
    },
}

# Sidebar Controls
with st.sidebar:
  st.header("Terminal Setup")
  cat = st.selectbox("Market Group", list(PAIRS.keys()))
  pair_label = st.selectbox("Select Pair", list(PAIRS[cat].keys()))
  ticker = PAIRS[cat][pair_label]

  tf_map = {
      "1 Minute": "1m",
      "2 Minutes": "2m",
      "3 Minutes": "3m",
      "5 Minutes": "5m",
      "30 Minutes": "30m",
      "1 Hour": "1h",
  }
  tf_display = st.selectbox("Select Timeframe", list(tf_map.keys()), index=5)
  timeframe = tf_map[tf_display]

  auto_log = st.checkbox("Auto-log on Analyse", value=True)

st.title("Candle Bias Meter")
st.markdown(f"**Selected:** `{pair_label} ({ticker})` · Timeframe: `{timeframe}`")

caps = {"1m": 7, "2m": 60, "3m": 60, "5m": 60, "30m": 60, "1h": 180}
lookback_days = caps.get(timeframe, 60)
st.caption(
    f"Note: yfinance restricts historical data for this timeframe. Looking"
    f" back up to {lookback_days} days."
)

analyse_btn = st.button("Analyse Selected Pair", type="primary")

if analyse_btn:
  with st.spinner("Fetching market feed and running analysis..."):
    df = fetch_pair_data(ticker, timeframe, max_days=lookback_days)

  if df.empty or len(df) < 5:
    st.error(
        "Could not retrieve enough bars for pattern analysis. Try a higher"
        " timeframe."
    )
  else:
    df = df.sort_index(ascending=True)
    df["Candle_Type"] = df.apply(categorize_candle, axis=1)

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    closed_df = df[df.index < now_utc].copy()
    if closed_df.empty:
      closed_df = df.iloc[:-1].copy()

    last_candle = closed_df.iloc[-1]
    last_type = last_candle["Candle_Type"]
    last_time = closed_df.index[-1]

    matches = closed_df[closed_df["Candle_Type"] == last_type]
    total_matches = len(matches)

    if total_matches > 0:
      bull_matches = len(matches[matches["Close"] > matches["Open"]])
      bear_matches = len(matches[matches["Close"] < matches["Open"]])
      up_pct = (bull_matches / total_matches) * 100
      down_pct = (bear_matches / total_matches) * 100
    else:
      up_pct, down_pct = 50.0, 50.0

    st.subheader("Analysis Results")
    m1, m2, m3 = st.columns(3)
    m1.metric("Last Closed Candle", last_type)
    m2.metric("Bullish Bias", f"{up_pct:.1f}%")
    m3.metric("Bearish Bias", f"{down_pct:.1f}%")

    st.write(
        f"*Candle timestamp: {last_time} UTC · Matching patterns found:"
        f" {total_matches} / {len(closed_df)} closed candles*"
    )

    st.subheader("Price Action")
    st.line_chart(df["Close"])

    st.subheader("RSI (14)")
    try:
      rsi_indicator = RSIIndicator(close=df["Close"], window=14)
      df["RSI"] = rsi_indicator.rsi()
      st.line_chart(df["RSI"])
    except Exception:
      st.warning("Could not compute RSI automatically.")

    if auto_log:
      try:
        conn = sqlite3.connect("patterns_log.db")
        cur = conn.cursor()
        cur.execute("""
                    CREATE TABLE IF NOT EXISTS pattern_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT,
                        pair TEXT,
                        tf TEXT,
                        candle_type TEXT,
                        up_bias REAL,
                        down_bias REAL
                    )
                """)
        cur.execute(
            """
                    INSERT INTO pattern_logs (timestamp, pair, tf, candle_type, up_bias, down_bias)
                    VALUES (?, ?, ?, ?, ?, ?)
                """,
            (
                str(last_time),
                ticker,
                timeframe,
                last_type,
                round(up_pct, 2),
                round(down_pct, 2),
            ),
        )
        conn.commit()
        conn.close()
        st.success("Analysis logged to patterns_log.db")
      except Exception as ex:
        st.error(f"Failed to log to database: {ex}")

    st.subheader("Recent Pattern Logs")
    try:
      conn = sqlite3.connect("patterns_log.db")
      logs_df = pd.read_sql_query(
          "SELECT * FROM pattern_logs ORDER BY id DESC LIMIT 10", conn
      )
      conn.close()
      if not logs_df.empty:
        st.dataframe(logs_df)
      else:
        st.info("No logs yet.")
    except Exception as ex:
      st.error(f"Error reading logs: {ex}")
