import pandas as pd
import numpy as np
import os
import glob
from ta.volatility import BollingerBands, AverageTrueRange
from ta.momentum import RSIIndicator
from ta.trend import MACD
from sklearn.preprocessing import StandardScaler

def load_data(raw_dir="data/raw"):
    all_files = glob.glob(os.path.join(raw_dir, "*.csv"))
    df_list = []
    
    for filename in all_files:
        df = pd.read_csv(filename)
        symbol = os.path.basename(filename).replace(".csv", "")
        df['Symbol'] = symbol
        df_list.append(df)
        
    return df_list

def preprocess_df(df):
    # Ensure Date is datetime
    df['Date'] = pd.to_datetime(df['Date'].astype(str).str.split(' ').str[0]) 
    # yfinance returns datetime with timezone, usually we just want date or handle it carefully.
    # The split is a quick fix if it comes as "YYYY-MM-DD 00:00:00-05:00"
    
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Handle Missing Values (simple ffill/bfill for prices)
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    # --- Feature Engineering ---
    
    # 1. Log Returns
    df['Close'] = df['Close'].replace(0, np.nan).ffill() 
    df['Log_Ret'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # 2. Historical Volatility (30 days annualized, simple proxy)
    # Volatility is usually std dev of log returns.
    # We'll use rolling windows.
    df['Vol_7d'] = df['Log_Ret'].rolling(window=7).std()
    df['Vol_30d'] = df['Log_Ret'].rolling(window=30).std()
    
    # 3. Technical Indicators using 'ta' library
    # Bollinger Bands
    bb = BollingerBands(close=df["Close"], window=20, window_dev=2)
    df['bb_bbm'] = bb.bollinger_mavg()
    df['bb_bbh'] = bb.bollinger_hband()
    df['bb_bbl'] = bb.bollinger_lband()
    df['bb_width'] = (df['bb_bbh'] - df['bb_bbl']) / df['bb_bbm'] # Good volatility indicator
    
    # ATR
    atr = AverageTrueRange(high=df["High"], low=df["Low"], close=df["Close"], window=14)
    df['atr'] = atr.average_true_range()
    
    # RSI
    rsi = RSIIndicator(close=df["Close"], window=14)
    df['rsi'] = rsi.rsi()
    
    # MACD
    macd = MACD(close=df["Close"])
    df['macd'] = macd.macd()
    
    # Liquidity Proxy: Volume * Close (Dollar Volume)
    df['Dollar_Volume'] = df['Close'] * df['Volume']
    df['Liquidity_MA_7'] = df['Dollar_Volume'].rolling(window=7).mean()
    
    # --- Target Variable Creation ---
    # Objective: Predict future volatility. 
    # Let's predict the volatility of the NEXT 7 days.
    # We shift the 'Vol_7d' backwards by 7 days? No, Vol_7d at index t is std(t-6...t).
    # We want std(t+1...t+7).
    # So we compute rolling(7).std() then shift(-7).
    
    indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=7)
    df['Target_Vol_Next_7d'] = df['Log_Ret'].rolling(window=indexer).std()
    
    # --- Clean up NaN created by lagging/rolling ---
    df.dropna(inplace=True)
    
    return df

def save_data(df_list, output_dir="data/processed"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Combine all for training a general model
    full_df = pd.concat(df_list, ignore_index=True)
    
    # Normalize Numerical Features?
    # Usually better to do this inside the training pipeline or save scalers.
    # But checking requierments: "Normalize and scale numerical features".
    # I'll simply save the rich CSV and handle scaling in the model script to avoid data leakage 
    # (fit scalar on train, transform test).
    
    # One-hot encode Symbol if we use it, but for a volatility model, 
    # it might be better to be symbol-agnostic or use symbol as categorical.
    # I will save the combined dataset.
    
    output_path = os.path.join(output_dir, "combined_crypto_data.csv")
    full_df.to_csv(output_path, index=False)
    print(f"Propcessed data saved to {output_path}")

if __name__ == "__main__":
    raw_dfs = load_data()
    if not raw_dfs:
        print("No data found in data/raw. Please run data_collection.py first.")
    else:
        processed_dfs = []
        for df in raw_dfs:
            processed_dfs.append(preprocess_df(df))
        
        save_data(processed_dfs)
