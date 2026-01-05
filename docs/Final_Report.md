# Final Project Report: Cryptocurrency Volatility Prediction

## 1. Executive Summary
This project aimed to build a machine learning model to forecast the volatility of cryptocurrency assets. By analyzing historical daily price and volume data, we engineered features representing market trends, momentum, and historical volatility. An XGBoost regression model was trained to predict the next 7-day rolling volatility. The final model achieved an RMSE of 0.020 and an R² score of 0.18 on unseen test data.

## 2. Methodology

### 2.1 Data Collection
- **Source**: Yahoo Finance API.
- **Scope**: Top 15 cryptocurrencies (BTC, ETH, BNB, XRP, SOL, etc.).
- **Period**: 5 years of historical OHLCV data.

### 2.2 Preprocessing & Feature Engineering
- **Cleaning**: Forward filling missing values.
- **Normalization**: Standard scaling applied to all features.
- **Key Features**:
    - **Historical Volatility**: 7-day and 30-day rolling standard deviation of log returns.
    - **Bollinger Band Width**: A strong indicator of expanding/contracting volatility.
    - **Technical Indicators**: RSI (14), ATR (14), MACD.
    - **Liquidity**: Daily Dollar Volume (Close * Volume).
- **Target Variable**: The standard deviation of log returns over the *next* 7 days.

### 2.3 Model Selection
- **Algorithm**: XGBoost Regressor.
- **Rationale**: XGBoost handles non-linear relationships well and is robust to outliers, which are common in crypto markets.
- **Training Process**:
    - Data split chronologically (80% Train, 20% Test) to simulate real-world forecasting.
    - Features scaled to mean 0, variance 1.

## 3. Findings & Performance
- **Model Evaluation Metrics**:
    - **RMSE (Root Mean Square Error)**: `0.0204` – This indicates the average deviation of our predicted volatility from the actual volatility is around 2%. Given daily crypto volatility often ranges from 2% to 10%, this is a reasonable baseline.
    - **MAE (Mean Absolute Error)**: `0.0141` – On average, the prediction is off by 1.4%.
    - **R² Score**: `0.182` – The model explains ~18% of the variance in future volatility. While this seems low, financial volatility is inherently stochastic and notoriously difficult to predict.

### 3.1 Feature Importance
Analysis of the model shows top predictors:
1.  **ATR (Average True Range)**: The most significant predictor of future volatility.
2.  **Recent Volatility (Vol_7d/Vol_30d)**: Volatility clusters; high recent volatility predicts high future volatility.
3.  **Bollinger Band Width**.

## 4. Conclusion & Future Work
The project successfully established a pipeline for volatility forecasting. The XGBoost model sets a solid baseline.
**Future Improvements**:
- **Deep Learning**: LSTM networks could capture longer temporal dependencies.
- **Sentiment Analysis**: Incorporating news/social media sentiment (e.g., Fear & Greed Index).
- **Hyperparameter Tuning**: Extensive GridSearch to optimize XGBoost parameters.

## 5. Deployment
A Streamlit application allows users to interactively select a cryptocurrency and view its predicted risk profile for the upcoming week based on live market data.
