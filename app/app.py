import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import joblib
import matplotlib.pyplot as plt
import os
import sys

# Ensure we can import from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from src.preprocessing import preprocess_df # Assuming this is accessible

# Set page config
st.set_page_config(page_title="Crypto Volatility Predictor", layout="wide")

st.title("Cryptocurrency Volatility Forecast")
st.markdown("""
This app predicts the **future volatility** (next 7 days) of a cryptocurrency using a Machine Learning model (XGBoost).
High volatility implies higher risk and potential for large price swings.
""")

# Sidebar
tickers = [
    "BTC-USD", "ETH-USD", "BNB-USD", "XRP-USD", "ADA-USD", 
    "SOL-USD", "DOGE-USD", "DOT-USD", "MATIC-USD", "LTC-USD"
]
selected_ticker = st.sidebar.selectbox("Select Cryptocurrency", tickers)

# Load Model
@st.cache_resource
def load_model():
    if os.path.exists("model_artifacts/volatility_model.pkl"):
        model = joblib.load("model_artifacts/volatility_model.pkl")
        scaler = joblib.load("model_artifacts/scaler.pkl")
        return model, scaler
    return None, None

model, scaler = load_model()

if st.button("Fetch Data & Predict"):
    if model is None:
        st.error("Model not found! Please run the training script first.")
    else:
        with st.spinner(f"Fetching data for {selected_ticker}..."):
            # Fetch last ~100 days to ensure we have enough for rolling windows
            df = yf.Ticker(selected_ticker).history(period="6mo")
            if df.empty:
                st.error("Could not fetch data.")
            else:
                st.subheader(f"Price History: {selected_ticker}")
                st.line_chart(df['Close'])
                
                # Preprocess
                # We need to manually add Date column as it might be index
                df = df.reset_index()
                # Run the same preprocessing pipeline
                # Note: preprocess_df expects 'Date' column and calculates targets
                # We want to predict for the *latest* point.
                # However, the preprocess_df shifts/drops rows for the target.
                # We need features for the *current* day to predict *future*.
                # So we act carefully.
                
                # We will adapt preprocess logic lightly here or use the function and take the last row
                # The function drops rows where target is NaN (which is the last 7 rows).
                # We want those rows for inference!
                
                # Let's manually generate features here to be safe and clear
                processed_df = df.copy()
                processed_df['Date'] = pd.to_datetime(processed_df['Date'].astype(str).str.split(' ').str[0])
                processed_df.ffill(inplace=True)
                
                # Log Ret
                processed_df['Close'] = processed_df['Close'].replace(0, np.nan).ffill()
                processed_df['Log_Ret'] = np.log(processed_df['Close'] / processed_df['Close'].shift(1))
                
                # Vol Features
                processed_df['Vol_7d'] = processed_df['Log_Ret'].rolling(window=7).std()
                processed_df['Vol_30d'] = processed_df['Log_Ret'].rolling(window=30).std()
                
                # TA
                from ta.volatility import BollingerBands, AverageTrueRange
                from ta.momentum import RSIIndicator
                from ta.trend import MACD
                
                bb = BollingerBands(close=processed_df["Close"], window=20, window_dev=2)
                processed_df['bb_width'] = (bb.bollinger_hband() - bb.bollinger_lband()) / bb.bollinger_mavg()
                
                atr = AverageTrueRange(high=processed_df["High"], low=processed_df["Low"], close=processed_df["Close"], window=14)
                processed_df['atr'] = atr.average_true_range()
                
                rsi = RSIIndicator(close=processed_df["Close"], window=14)
                processed_df['rsi'] = rsi.rsi()
                
                macd = MACD(close=processed_df["Close"])
                processed_df['macd'] = macd.macd()
                
                processed_df['Dollar_Volume'] = processed_df['Close'] * processed_df['Volume']
                
                features = [
                    'Vol_7d', 'Vol_30d', 'bb_width', 
                    'atr', 'rsi', 'macd', 'Dollar_Volume'
                ]
                
                # Take the latest row that has all these features available
                last_row = processed_df.iloc[-1]
                
                # Check for NaNs
                if last_row[features].isnull().any():
                    st.warning("Not enough data to generate features for the very last day (moving averages need lag). Using the most recent valid data point.")
                    valid_rows = processed_df.dropna(subset=features)
                    if valid_rows.empty:
                        st.error("Not enough history to compute features.")
                    else:
                        last_row = valid_rows.iloc[-1]
                
                input_data = last_row[features].values.reshape(1, -1)
                input_scaled = scaler.transform(input_data)
                
                prediction = model.predict(input_scaled)[0]
                
                st.subheader("Volatility Prediction")
                st.metric(label="Predicted Volatility (Next 7 Days Std Dev)", value=f"{prediction:.4f}")
                
                st.info(f"Input Features for Prediction (Date: {last_row['Date'].date()}):")
                st.write(last_row[features].to_frame().T)
                
                # Interpretation
                if prediction > 0.05:
                    st.error("High Risk: Significant fluctuations expected.")
                elif prediction > 0.02:
                    st.warning("Moderate Risk: Normal market movements.")
                else:
                    st.success("Low Risk: Market expected to be stable.")

if __name__ == "__main__":
    pass
