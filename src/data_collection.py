import yfinance as yf
import pandas as pd
import os

def fetch_data(tickers, period="5y", save_dir="data/raw"):
    """
    Fetches historical data for given tickers and saves them as CSV files.
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    print(f"Fetching data for {len(tickers)} cryptocurrencies...")
    
    for ticker_symbol in tickers:
        print(f"Downloading {ticker_symbol}...")
        try:
            ticker = yf.Ticker(ticker_symbol)
            df = ticker.history(period=period)
            
            if df.empty:
                print(f"No data found for {ticker_symbol}")
                continue
            
            # Save to CSV
            file_path = os.path.join(save_dir, f"{ticker_symbol}.csv")
            df.to_csv(file_path)
            print(f"Saved {ticker_symbol} to {file_path}")
            
        except Exception as e:
            print(f"Error fetching {ticker_symbol}: {e}")

if __name__ == "__main__":
    # Top cryptocurrencies roughly matching the "50+ records" scope, 
    # but starting with major ones for the model.
    tickers = [
        "BTC-USD", "ETH-USD", "BNB-USD", "XRP-USD", "ADA-USD", 
        "SOL-USD", "DOGE-USD", "DOT-USD", "MATIC-USD", "LTC-USD",
        "TRX-USD", "SHIB-USD", "AVAX-USD", "LINK-USD", "ATOM-USD"
    ]
    fetch_data(tickers)
