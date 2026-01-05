# Low-Level Design (LLD) Document

## 1. Data Collection Module (`src/data_collection.py`)
- **Function**: `fetch_data(tickers, period, save_dir)`
- **Library**: `yfinance`
- **Process**:
    1. Iterates through the list of provided tickers.
    2. Downloads historical data using `yf.Ticker(symbol).history()`.
    3. Checks if data is empty.
    4. Saves valid dataframes as CSV files in `data/raw/{symbol}.csv`.

## 2. Preprocessing & Feature Engineering Module (`src/preprocessing.py`)
- **Function**: `load_data(raw_dir)`
    - Reads all CSVs from `data/raw` and appends a `Symbol` column.
- **Function**: `preprocess_df(df)`
    - **Cleaning**: `ffill`, `bfill` to handle missing prices. convert Date to datetime.
    - **Feature Engineering**:
        - `Log_Ret`: Natural log of daily return.
        - `Vol_7d`, `Vol_30d`: Rolling standard deviation of returns.
        - `bb_width`: (Upper - Lower) / Middle Bollinger Band.
        - `atr`: Average True Range using `ta.volatility`.
        - `rsi`: Relative Strength Index using `ta.momentum`.
        - `macd`: MACD trend indicator.
        - `Dollar_Volume`: Close * Volume.
    - **Target Creation**:
        - `Target_Vol_Next_7d`: Rolling 7-day volatility calculated on *future* returns (using `FixedForwardWindowIndexer`).
    - **Cleanup**: Drops rows with NaN values (due to rolling windows and future shifting).
- **Function**: `save_data(df_list, output_dir)`
    - Concatenates all processed dataframes.
    - Saves to `data/processed/combined_crypto_data.csv`.

## 3. Model Training Module (`src/train_model.py`)
- **Process**:
    1. Loads processed data.
    2. Sorts by Date.
    3. Splits data into Train (80%) and Test (20%) sequentially to respect time series nature.
    4. **Scaling**: Fits `StandardScaler` on Train data, transforms Test data. Saves scaler.
    5. **Model**: Initializes `XGBRegressor` (Gradient Boosting).
    6. **Training**: Fits model to predicting `Target_Vol_Next_7d`.
    7. **Evaluation**: Computes RMSE, MAE, R2 on Test set.
    8. **Artifacts**: Saves model (`volatility_model.pkl`), feature importance plot, and prediction plot.

## 4. Web Application (`app/app.py`)
- **Framework**: Streamlit.
- **Features**:
    - Sidebar for Ticker selection.
    - Loads pre-trained model and scaler.
    - Fetches live data (last 6 months) for selected ticker.
    - Applies same feature engineering steps (carefully handling the "last row" context).
    - Predicts volatility for the *upcoming* week.
    - Displays interpretation (High/Low risk).
