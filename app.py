import streamlit as st import pandas as pd import numpy as np import plotly.graph_objects
as go
st.set_page_config(page_title="Trading Dashboard", layout="wide")
st.title("📈 Advanced Trading & Analytics Dashboard")
Sidebar controls
st.sidebar.header("Configuration") symbol = st.sidebar.selectbox("Select Asset", ["EUR/USD
(OTC)", "GBP/USD", "BTC/USD", "ETH/USD"]) timeframe =
st.sidebar.selectbox("Timeframe", ["1m", "5m", "15m", "1h", "1d"]) bars_count =
st.sidebar.slider("Number of Bars", 50, 1000, 300)
st.sidebar.markdown("---") st.sidebar.subheader("Strategy Settings") rsi_period =
st.sidebar.slider("RSI Period", 7, 28, 14) sma_fast = st.sidebar.slider("Fast SMA", 5, 50, 20)
sma_slow = st.sidebar.slider("Slow SMA", 20, 200, 50)
def fetch_closed_candles(symbol: str, timeframe: str, bars: int = 300) -> pd.DataFrame:
np.random.seed(42) dates = pd.date_range(end=pd.Timestamp.now(), periods=bars,
freq='1min' if '1m' in timeframe else '1h') base_price = 1.0740 if "EUR" in symbol else
65000.0 if "BTC" in symbol else 2500.0 returns = np.random.normal(0, 0.0005, bars)
price_series = base_price * (1 + returns).cumprod()
df = pd.DataFrame({ 'timestamp': dates, 'open': price_series * (1 + np.random.normal(0,
0.0002, bars)), 'high': price_series * (1 + abs(np.random.normal(0, 0.0005, bars))), 'low':
price_series * (1 - abs(np.random.normal(0, 0.0005, bars))), 'close': price_series, 'volume':
np.random.randint(100, 10000, bars) }) return df
df = fetch_closed_candles(symbol, timeframe, bars_count)
Indicators calculation
df['SMA_Fast'] = df['close'].rolling(window=sma_fast).mean() df['SMA_Slow'] =
df['close'].rolling(window=sma_slow).mean()
delta = df['close'].diff() gain = (delta.where(delta > 0, 0)).rolling(window=rsi_period).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=rsi_period).mean() rs = gain / loss df['RSI']
= 100 - (100 / (1 + rs))
Main Chart
fig = go.Figure(data=[go.Candlestick( x=df['timestamp'], open=df['open'], high=df['high'],
low=df['low'], close=df['close'], name='Candles' )])
fig.add_trace(go.Scatter(x=df['timestamp'], y=df['SMA_Fast'], mode='lines', name=f'SMA
{sma_fast}', line=dict(color='orange', width=1.5))) fig.add_trace(go.Scatter(x=df['timestamp'],
y=df['SMA_Slow'], mode='lines', name=f'SMA {sma_slow}', line=dict(color='cyan',
width=1.5)))
fig.update_layout(title=f'{symbol} Price Chart', xaxis_rangeslider_visible=False, height=550,
template='plotly_dark') st.plotly_chart(fig, use_container_width=True) Metrics
col1, col2, col3, col4 = st.columns(4) col1.metric("Current Price", f"{df['close'].iloc[-1]:.5f}",
f"{df['close'].iloc[-1] - df['close'].iloc[-2]:.5f}") col2.metric("RSI", f"{df['RSI'].iloc[-1]:.2f}")
col3.metric("24h High", f"{df['high'].max():.5f}") col4.metric("24h Low", f"{df['low'].min():.5f}")
st.subheader("Recent Market Data") st.dataframe(df.tail(10), use_container_width=True)
