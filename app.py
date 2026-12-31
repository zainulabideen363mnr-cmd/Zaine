import datetime
from datetime import timedelta
import numpy as np
import pandas as pd
import streamlit as st
from ta.momentum import RSIIndicator
import yfinance as yf

# Page Setup
st.set_page_config(page_title="Candle Bias Meter", layout="wide")

# Custom CSS for Loader Animation, Scan Ring & Bias Bar
st.markdown(
    """
    <style>
    @keyframes pulse-ring {
        0% { transform: scale(0.94); opacity: 0.9; box-shadow: 0 0 0 0 rgba(59, 130, 246, 0.65); }
        50% { transform: scale(1.07); opacity: 0.55; box-shadow: 0 0 0 22px rgba(59, 130, 246, 0); }
        100% { transform: scale(0.94); opacity: 0.9; box-shadow: 0 0 0 0 rgba(59, 130, 246, 0); }
    }
    @keyframes spin-slow {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    @keyframes shimmer {
        0% { background-position: -200% 0; }
        100% { background-position: 200% 0; }
    }
    .anim-container {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 28px 12px;
        gap: 14px;
    }
    .orbit-wrap {
        position: relative;
        width: 132px;
        height: 132px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .orbit-ring {
        position: absolute;
        inset: 0;
        border-radius: 50%;
        border: 3px dashed #60a5fa;
        animation: spin-slow 4.5s linear infinite;
    }
    .pulsing-circle {
        width: 108px;
        height: 108px;
        border-radius: 50%;
        background: radial-gradient(circle, #3b82f6 0%, #1e1b4b 78%);
        animation: pulse-ring 1.7s infinite;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #ffffff;
        font-weight: 700;
        font-size: 0.8rem;
        line-height: 1.25;
        text-align: center;
        z-index: 2;
    }
    .scan-text {
        font-size: 0.9rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        background: linear-gradient(90deg, #93c5fd, #ffffff, #60a5fa);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shimmer 2.2s linear infinite;
    }
    .bias-bar {
        display: flex;
        width: 100%;
        height: 16px;
        border-radius: 999px;
        overflow: hidden;
        background: #27272a;
        margin: 8px 0 18px 0;
        transition: all 0.4s ease;
    }
    .bias-up {
        background: linear-gradient(90deg, #15803d, #22c55e);
        transition: width 0.5s ease;
    }
    .bias-down {
        background: linear-gradient(90deg, #ef4444, #991b1b);
        transition: width 0.5s ease;
    }
    .signal-pill {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.88rem;
        margin-bottom: 10px;
        animation: pulse-ring 2.6s infinite;
    }
    .signal-up {
        background: rgba(34, 197, 94, 0.16);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.45);
    }
    .signal-down {
        background: rgba(239, 68, 68, 0.16);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.45);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=600)
def fetch_pair_data(
    ticker: str, tf_val: str, max_days: int = 180
) -> pd.DataFrame:
  end = datetime.datetime.now(datetime.timezone.utc)
  start = end - timedelta(days=max_days)
  df = yf.download(
      ticker, start=start, end=end, interval=tf_val, progress=False
  )
  if df is None or df.empty:
    return pd.DataFrame()
  if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
  required = {"Open", "High", "Low", "Close"}
  if not required.issubset(set(df.columns)):
    return pd.DataFrame()
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
  if df.index.tzinfo is None:
    df.index = df.index.tz_localize(datetime.timezone.utc)
  else:
    df.index = df.index.tz_convert(datetime.timezone.utc)
  return df


def categorize_candle(row):
  body = abs(row["Close"] - row["Open"])
  total = row["High"] - row["Low"]
  upper_wick = row["High"] - max(row["Close"], row["Open"])
  lower_wick = min(row["Close"], row["Open"]) - row["Low"]

  if (total == 0) or (body / total < 0.1):
    return "Doji"
  elif body / total > 0.6:
    return "Bullish Marubozu" if row["Close"] > row["Open"] else "Bearish Marubozu"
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

st.title("Candle Bias Meter")
st.markdown(f"**Selected:** `{pair_label} ({ticker})` · Timeframe: `{timeframe}`")

caps = {"1m": 7, "2m": 60, "3m": 60, "5m": 60, "30m": 60, "1h": 180}
lookback_days = caps.get(timeframe, 60)
st.caption(f"Lookback window: {lookback_days} days.")

analyse_btn = st.button("Analyse Selected Pair", type="primary")

if analyse_btn:
  anim_placeholder = st.empty()
  with anim_placeholder.container():
    st.markdown(
        """
        <div class="anim-container">
            <div class="orbit-wrap">
                <div class="orbit-ring"></div>
                <div class="pulsing-circle">SCANNING<br>CANDLES</div>
            </div>
            <div class="scan-text">Fetching live feed &amp; calculating RSI bias...</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

  df = fetch_pair_data(ticker, timeframe, max_days=lookback_days)

  if df.empty or len(df) < 15:
    anim_placeholder.empty()
    st.error(
        "Could not retrieve enough bars for pattern/RSI analysis. Try a higher"
        " timeframe."
    )
  else:
    df = df.sort_index(ascending=True)
    df["Candle_Type"] = df.apply(categorize_candle, axis=1)
    df["RSI"] = RSIIndicator(close=df["Close"], window=14).rsi()

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    closed_df = df[df.index < now_utc].copy()
    if len(closed_df) < 2:
      closed_df = df.iloc[:-1].copy() if len(df) > 1 else df.copy()

    last_candle = closed_df.iloc[-1]
    last_type = last_candle["Candle_Type"]
    last_rsi = last_candle["RSI"]
    last_time = closed_df.index[-1]

    # Weighted probability bias from price movement, candle body, and RSI
    body_sizes = (closed_df["Close"] - closed_df["Open"]).abs()
    avg_body = float(body_sizes.mean()) if not body_sizes.empty else 0.0
    price_change = closed_df["Close"].diff().fillna(0.0)

    bullish_weight = float(price_change[price_change > 0].sum() + (avg_body * 0.5))
    bearish_weight = float(
        price_change[price_change < 0].abs().sum() + (avg_body * 0.5)
    )

    if pd.notna(last_rsi):
      rsi_tilt = np.clip((50.0 - float(last_rsi)) / 50.0, -0.35, 0.35)
      total_base = max(bullish_weight + bearish_weight, 1e-9)
      bullish_weight = max(0.0, bullish_weight + rsi_tilt * total_base * 0.15)
      bearish_weight = max(0.0, bearish_weight - rsi_tilt * total_base * 0.15)

    total_weight = bullish_weight + bearish_weight
    if total_weight > 0:
      up_pct = (bullish_weight / total_weight) * 100.0
      down_pct = (bearish_weight / total_weight) * 100.0
    else:
      up_pct, down_pct = 50.0, 50.0

    is_up = up_pct >= down_pct
    direction_label = "UP / Bullish" if is_up else "DOWN / Bearish"
    pill_class = "signal-up" if is_up else "signal-down"

    anim_placeholder.empty()

    st.subheader("Analysis Results")
    st.markdown(
        f'<div class="signal-pill {pill_class}">ACTIVE BIAS: {direction_label}</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Bias Direction", direction_label)
    m2.metric("Last Closed Candle", last_type)
    m3.metric("Bullish Bias", f"{up_pct:.1f}%")
    m4.metric("Bearish Bias", f"{down_pct:.1f}%")
    m5.metric("RSI (14)", f"{last_rsi:.1f}" if pd.notna(last_rsi) else "N/A")

    st.markdown(
        f"""
        <div class="bias-bar">
            <div class="bias-up" style="width: {up_pct:.1f}%;"></div>
            <div class="bias-down" style="width: {down_pct:.1f}%;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write(
        f"*Candle timestamp: {last_time} UTC · Data span: {len(closed_df)}"
        " bars*"
    )

    st.subheader("Price Action")
    st.line_chart(df["Close"])

    st.subheader("RSI (14)")
    st.line_chart(df["RSI"].dropna())
