import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_lottie import st_lottie

st.set_page_config(page_title="Trading Analysis &amp; Backtester", layout="wide")

# ----------------------------
# 1. Lottie Animation Helper &amp; Default URL
# ----------------------------
DEFAULT_LOTTIE_URL = "https://assets5.lottiefiles.com/packages/lf20_jcikwtux.json"

def load_lottie_url(url: str):
    """Fetch a Lottie animation JSON from a URL."""
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None

# ----------------------------
# 2. Sample Data Generator
# ----------------------------
def fetch_closed_candles(symbol: str, timeframe: str, bars: int = 300) -&gt; pd.DataFrame:
    """Return historical OHLCV candles with the still-forming live candle dropped."""
    np.random.seed(42)
    dates = pd.date_range(end=pd.Timestamp.utcnow(), periods=bars + 1, freq="15min")
    returns = np.random.normal(0.0002, 0.005, size=bars + 1)
    close = 100 * np.exp(np.cumsum(returns))
    high = close * (1 + np.abs(np.random.normal(0, 0.002, size=bars + 1)))
    low = close * (1 - np.abs(np.random.normal(0, 0.002, size=bars + 1)))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    volume = np.random.randint(100, 1500, size=bars + 1)
    
    df = pd.DataFrame({
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume
    }, index=dates)
    return df.iloc[:-1].copy()

# ----------------------------
# 3. Historical Backtesting (Closed Candles Only)
# ----------------------------
def generate_sma_signals(df: pd.DataFrame, fast: int = 10, slow: int = 30) -&gt; pd.DataFrame:
    """Compute SMA crossover signals using closed candles."""
    out = df.copy()
    out["sma_fast"] = out["close"].rolling(fast).mean()
    out["sma_slow"] = out["close"].rolling(slow).mean()
    out["raw_signal"] = np.where(out["sma_fast"] &gt; out["sma_slow"], 1, -1)
    out["position"] = out["raw_signal"].shift(1).fillna(0)
    return out

def backtest_closed_candles(df: pd.DataFrame, initial_capital: float = 10000.0, fee_pct: float = 0.001) -&gt; dict:
    """Backtest strategy returns strictly on closed candles."""
    bt = df.copy()
    bt["ret"] = bt["close"].pct_change().fillna(0.0)
    bt["trades"] = bt["position"].diff().abs().fillna(0.0)
    bt["strategy_ret"] = (bt["position"] * bt["ret"]) - (bt["trades"] * fee_pct)
    bt["equity"] = initial_capital * (1 + bt["strategy_ret"]).cumprod()
    
    total_return = (bt["equity"].iloc[-1] / initial_capital) - 1
    peak = bt["equity"].cummax()
    max_drawdown = ((bt["equity"] - peak) / peak).min()
    sharpe = np.sqrt(252) * bt["strategy_ret"].mean() / bt["strategy_ret"].std() if bt["strategy_ret"].std() &gt; 0 else 0.0
    
    return {
        "data": bt,
        "total_return_pct": total_return * 100,
        "max_drawdown_pct": max_drawdown * 100,
        "sharpe": sharpe,
        "final_equity": bt["equity"].iloc[-1],
        "num_trades": int(bt["trades"].sum() // 2)
    }

# ----------------------------
# 4. Sidebar Controls
# ----------------------------
st.sidebar.header("Configuration")
symbol = st.sidebar.text_input("Symbol", value="BTC/USDT")
timeframe = st.sidebar.selectbox("Timeframe", ["5m", "15m", "1h", "4h", "1d"], index=1)
fast_len = st.sidebar.number_input("Fast SMA", min_value=3, max_value=50, value=10)
slow_len = st.sidebar.number_input("Slow SMA", min_value=10, max_value=200, value=30)
initial_capital = st.sidebar.number_input("Initial Capital ($)", min_value=100, value=10000)

run_btn = st.sidebar.button("Run Market Analysis &amp; Backtest", type="primary")

# ----------------------------
# 5. Main Layout
# ----------------------------
st.title("AI Trading Analysis &amp; Backtester")
st.caption("Live processing status with closed-candle historical backtesting and embedded Lottie animation.")

col_anim, col_status = st.columns([1, 3])

if run_btn:
    with col_anim:
        lottie_json = load_lottie_url(DEFAULT_LOTTIE_URL)
        if lottie_json:
            st_lottie(lottie_json, height=160, key="market_scan_anim")
        else:
            st.info("Loading animation...")
            
    with col_status:
        with st.status("Analyzing market...", expanded=True) as status:
            st.write("Scanning market data...")
            df_closed = fetch_closed_candles(symbol, timeframe)
            time.sleep(0.8)
            
            st.write("Analyzing price action...")
            df_signals = generate_sma_signals(df_closed, fast=fast_len, slow=slow_len)
            time.sleep(0.8)
            
            st.write("Running historical backtest on closed candles...")
            results = backtest_closed_candles(df_signals, initial_capital=initial_capital)
            time.sleep(0.5)
            
            status.update(label="Analysis complete", state="complete", expanded=False)

    # Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final Equity", "$" + f"{results['final_equity']:,.2f}")
    m2.metric("Total Return", f"{results['total_return_pct']:.2f}%")
    m3.metric("Max Drawdown", f"{results['max_drawdown_pct']:.2f}%")
    m4.metric("Sharpe Ratio", f"{results['sharpe']:.2f}")

    # Charts
    st.subheader(f"{symbol} ({timeframe}) Price &amp; SMAs (Closed Candles)")
    st.line_chart(results["data"][["close", "sma_fast", "sma_slow"]])

    st.subheader("Equity Curve")
    st.line_chart(results["data"][["equity"]])

    with st.expander("View Backtest Data (last 20 closed candles)"):
        st.dataframe(results["data"].tail(20), use_container_width=True)
else:
    st.info("Configure parameters in the sidebar and click **Run Market Analysis &amp; Backtest**.")

