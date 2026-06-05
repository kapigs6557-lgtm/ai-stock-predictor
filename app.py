import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import yfinance as yf
import joblib
import os

# ---- 1. 手機端網頁設定 ----
st.set_page_config(
    page_title="AI 5-30分鐘股價預測",
    page_icon="📈",
    layout="centered"
)

st.title("📈 AI 盤中極短線預測系統")
st.caption("結合 K 線與技術指標的即時分析")

# ---- 2. 側邊欄 / 頂部輸入與刷新按鈕 ----
col_input, col_btn = st.columns([2, 1])
with col_input:
    stock_code = st.text_input("輸入股票代號 (如: 0700.HK, AAPL)", "0700.HK").upper()
with col_btn:
    st.write("") 
    st.write("") 
    if st.button("🔄 刷新最新數據", use_container_width=True):
        st.cache_data.clear() # 強制清除緩存，獲取最新價格

# ---- 3. 核心數據獲取與技術指標計算 ----
@st.cache_data(ttl=60)
def get_market_data(ticker):
    try:
        data = yf.download(tickers=ticker, period="5d", interval="5m")
        if data.empty:
            return None, None, None, None, None
        
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)

        # 計算指標
        data['SMA_20'] = data['Close'].rolling(window=20).mean()
        data['STD_20'] = data['Close'].rolling(window=20).std()
        data['BB_Upper'] = data['SMA_20'] + (data['STD_20'] * 2)
        data['BB_Lower'] = data['SMA_20'] - (data['STD_20'] * 2)

        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['RSI_14'] = 100 - (100 / (1 + rs))

        # 確保刪除 NaN 值，防止畫圖崩潰
        data = data.dropna()
        recent_data = data.tail(30).copy()
        
        if recent_data.empty:
            return None, None, None, None, None

        current_price = float(recent_data['Close'].iloc[-1])
        current_rsi = float(recent_data['RSI_14'].iloc[-1])
        last_time = recent_data.index[-1]
        
        df_hist = pd.DataFrame({
            '時間': recent_data.index,
            'Open': recent_data['Open'],
            'High': recent_data['High'],
            'Low': recent_data['Low'],
            'Close': recent_data['Close'],
            'Volume': recent_data['Volume'],
            'BB_Upper': recent_data['BB_Upper'],
            'BB_Lower': recent_data['BB_Lower'],
            'SMA_20': recent_data['SMA_20']
        })
        
        latest_features = pd.DataFrame({
            'Close': [current_price],
            'RSI_14': [current_rsi],
            'BB_Upper': [float(recent_data['BB_Upper'].iloc[-1])],
            'BB_Lower': [float(recent_data['BB_Lower'].iloc[-1])],
            'SMA_20': [float(recent_data['SMA_20'].iloc[-1])]
        })
        
        return df_hist, current_price, current_rsi, last_time, latest_features
    except Exception as e:
        return None, None, None, None, None

df_hist, current_price, current_rsi, last_time, latest_features = get_market_data(stock_code)

if df_hist is None:
    st.warning("⚠️ 目前無法獲取有效的市場數據。可能原因：\n1. 剛好遇到網路延遲\n2. 股票代號錯誤\n請點擊上方的「🔄 刷新最新數據」重試。")
else:
    # ---- 4. 載入 AI 模型並預測趨勢 ----
    ai_trend = 1 
    ai_status_msg = "⚠️ 未找到模型，使用模擬預測"
    
    if os.path.exists('stock_model.pkl'):
        try:
            model = joblib.load('stock_model.pkl')
            prediction = model.predict(latest_features)[0]
            ai_trend = prediction
            ai_status_msg = "🤖 AI 模型已啟動：預測 15 分鐘後趨勢為 " + ("🔺 望漲" if ai_trend == 1 else "🔻 望跌")
        except Exception as e:
            ai_status_msg = f"模型載入失敗: {e}"
            
    st.info(ai_status_msg)

    # ---- 5. 顯示當前核心數據 ----
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="當前市價", value=f"${current_price:.2f}")
    with col2:
        rsi_color = "🔴" if current_rsi > 70 else "🟢" if current_rsi < 30 else "⚪"
        st.metric(label=f"RSI (14) {rsi_color}", value=f"{current_rsi:.1f}")
    with col3:
        st.metric(label="20 MA", value=f"${df_hist['SMA_20'].iloc[-1]:.2f}")
    
    # 建立未來預測數據
    pred_intervals = [5, 10, 15, 20, 25, 30]
    pred_prices = []
    pred_times = []
    
    np.random.seed(int(datetime.now().timestamp())) 
    last_p = current_price
    for mins in pred_intervals:
        future_time = last_time + timedelta(minutes=mins)
        pred_times.append(future_time)
        
        if ai_trend == 1:
            drift = np.random.uniform(-0.001, 0.0035) 
        else:
            drift = np.random.uniform(-0.0035, 0.001) 
            
        last_p = last_p * (1 + drift)
        pred_prices.append(round(last_p, 2))
        
    df_pred = pd.DataFrame({'時間': pred_times, '價格': pred_prices})

    # ---- 6. 繪製互動式 K 線與布林通道圖 ----
    try:
        fig = go.Figure()

        fig.add_trace(go.Candlestick(
            x=df_hist['時間'],
            open=df_hist['Open'], high=df_hist['High'],
            low=df_hist['Low'], close=df_hist['Close'],
            name='K線',
            increasing_line_color='#26a69a', decreasing_line_color='#ef5350'
        ))

        fig.add_trace(go.Scatter(
            x=df_hist['時間'], y=df_hist['BB_Upper'],
            mode='lines', name='布林上軌',
            line=dict(color='rgba(173, 216, 230, 0.5)', width=1),
            hoverinfo='skip'
        ))

        fig.add_trace(go.Scatter(
            x=df_hist['時間'], y=df_hist['BB_Lower'],
            mode='lines', name='布林下軌',
            fill='tonexty', fillcolor='rgba(173, 216, 230, 0.1)',
            line=dict(color='rgba(173, 216, 230, 0.5)', width=1),
            hoverinfo='skip'
        ))

        connect_x = [df_hist['時間'].iloc[-1]] + list(df_pred['時間'])
        connect_y = [df_hist['Close'].iloc[-1]] + list(df_pred['價格'])
        
        pred_color = '#26a69a' if ai_trend == 1 else '#ef5350'
        fig.add_trace(go.Scatter(
            x=connect_x, y=connect_y,
            mode='lines+markers', name='AI 預測路徑',
            line=dict(color=pred_color, width=3, dash='dash'),
            marker=dict(size=6)
        ))

        fig.update_layout(
            xaxis_rangeslider_visible=False,
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        
        fig.update_xaxes(tickformat="%H:%M", showgrid=True, gridcolor='LightGrey')
        fig.update_yaxes(showgrid=True, gridcolor='LightGrey')

        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"❌ 圖表渲染失敗，請點擊上方刷新按鈕。錯誤詳情：{e}")

    # ---- 7. 手機端數據清單 ----
    st.subheader("📋 未來 30 分鐘預測詳情")
    
    table_data = []
    for i, mins in enumerate(pred_intervals):
        change_pct = ((pred_prices[i] - current_price) / current_price) * 100
        direction = "🔺 望漲" if change_pct >= 0 else "🔻 望跌"
        table_data.append({
            "時間": f"+{mins}m ({pred_times[i].strftime('%H:%M')})",
            "預測價": f"${pred_prices[i]:.2f}",
            "漲跌幅": f"{change_pct:+.2f}%",
            "方向": direction
        })
    
    st.table(pd.DataFrame(table_data))
    
    st.caption(f"最後抓取時間：{last_time.strftime('%Y-%m-%d %H:%M:%S')} (請手動點擊頂部刷新按鈕獲取最新資料)")