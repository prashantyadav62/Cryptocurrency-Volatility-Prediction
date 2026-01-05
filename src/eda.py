import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

def generate_eda_report():
    data_path = "data/processed/combined_crypto_data.csv"
    if not os.path.exists(data_path):
        print("Data not available.")
        return

    df = pd.read_csv(data_path)
    if not os.path.exists("docs/images"):
        os.makedirs("docs/images")
        
    print("Generating EDA...")
    
    # 1. Distribution of Log Returns
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Log_Ret'], bins=100, kde=True)
    plt.title("Distribution of Daily Log Returns")
    plt.savefig("docs/images/log_ret_dist.png")
    plt.close()
    
    # 2. Correlation Matrix
    cols = ['Log_Ret', 'Vol_7d', 'Vol_30d', 'bb_width', 'atr', 'rsi', 'macd', 'Dollar_Volume', 'Target_Vol_Next_7d']
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.savefig("docs/images/correlation_heatmap.png")
    plt.close()
    
    # 3. Volatility over time for a sample (BTC-USD)
    btc_df = df[df['Symbol'] == 'BTC-USD']
    if not btc_df.empty:
        plt.figure(figsize=(12, 6))
        plt.plot(pd.to_datetime(btc_df['Date']), btc_df['Vol_30d'])
        plt.title("BTC-USD 30-Day Rolling Volatility")
        plt.xlabel("Date")
        plt.ylabel("Volatility")
        plt.savefig("docs/images/btc_volatility.png")
        plt.close()
        
    print("EDA plots saved to docs/images/")
    
    # Create Markdown Report
    with open("docs/EDA_Report.md", "w") as f:
        f.write("# Exploratory Data Analysis Report\n\n")
        f.write("## 1. Distribution of Returns\n")
        f.write("![Log Returns](images/log_ret_dist.png)\n\n")
        f.write("Most returns are centered around zero, indicating a stable mean, but fat tails suggest high kurtosis (extreme events).\n\n")
        
        f.write("## 2. Correlation Analysis\n")
        f.write("![Correlation](images/correlation_heatmap.png)\n\n")
        f.write("We observe high correlation between short-term and long-term volatility measures. Bollinger Band width is also a strong proxy for volatility.\n\n")
        
        f.write("## 3. Volatility Trends (BTC Example)\n")
        f.write("![BTC Volatility](images/btc_volatility.png)\n\n")
        f.write("Volatility clusters over time (periods of high volatility are followed by high volatility).\n")

if __name__ == "__main__":
    generate_eda_report()
