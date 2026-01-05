# Pipeline Architecture

## Data Flow Pipeline

The system follows a linear pipeline architecture designed for reproducibility and automation.

### 1. Data Ingestion Layer
- **Source**: Yahoo Finance API (Public Cryptocurrency Data).
- **Format**: Time-series data (OHLCV).
- **Storage**: Raw CSV files stored in local file system (`data/raw/`).

### 2. Data Processing Layer
- **Preprocessing**: 
    - Handling missing values (Forward Fill).
    - Date parsing and sorting.
- **Feature Extraction**:
    - **Trend**: Moving Averages, MACD.
    - **Momentum**: RSI.
    - **Volatility**: Rolling Standard Deviation, ATR, Bollinger Band Width.
    - **Liquidity**: Dollar Volume.
- **Transforation**:
    - Logarithmic Returns transformation for stationarity.
    - Forward-looking target generation (Next 7 days volatility).
- **Output**: Unified processed CSV (`data/processed/combined_crypto_data.csv`).

### 3. Modeling Layer
- **Algorithm**: XGBoost (Extreme Gradient Boosting) Regressor.
- **Training Strategy**: 
    - Time-Series Split (Train on past, Test on future).
    - Standardization of features (Mean=0, Std=1).
- **Validation**:
    - RMSE (Root Mean Squared Error).
    - MAE (Mean Absolute Error).
    - R-Squared (Coeff of Determination).

### 4. Deployment Layer
- **Interface**: Streamlit Web App.
- **Inference Engine**:
    - Loads saved model artifacts (`pkl` files).
    - Computes features on-the-fly for the latest available data.
    - Generates scalar prediction for volatility.

## Graphical Representation

```mermaid
graph TD
    A[YFinance API] -->|Fetch OHLCV| B(Raw CSVs)
    B --> C[Preprocessing Script]
    C -->|Calculate Indicators| D[Feature Engineering]
    D -->|Shift -7 Days| E[Target Generation]
    E --> F(Processed Dataset)
    F --> G[Train/Test Split]
    G --> H[XGBoost Training]
    H --> I[Model Artifacts]
    I --> J[Streamlit App]
    K[User Request] --> J
    J -->|Predict| L[Volatility Score]
```
