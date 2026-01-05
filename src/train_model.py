import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

def train():
    data_path = "data/processed/combined_crypto_data.csv"
    if not os.path.exists(data_path):
        print("Data not found!")
        return

    df = pd.read_csv(data_path)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Sort by date
    df = df.sort_values('Date')
    
    # Define Features and Target
    features = [
        'Vol_7d', 'Vol_30d', 'bb_width', 
        'atr', 'rsi', 'macd', 'Dollar_Volume'
    ] # Add more if available
    
    target = 'Target_Vol_Next_7d'
    
    # Filter out any lingering NaNs
    df = df.dropna(subset=features + [target])
    
    X = df[features]
    y = df[target]
    
    # Time-Series Split: Use last 20% for testing
    split_index = int(len(df) * 0.8)
    
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    
    print(f"Training shapes: X_train: {X_train.shape}, X_test: {X_test.shape}")
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save Scaler
    if not os.path.exists("model_artifacts"):
        os.makedirs("model_artifacts")
    joblib.dump(scaler, "model_artifacts/scaler.pkl")
    
    # Model: XGBoost Regressor
    model = xgb.XGBRegressor(
        n_estimators=100, 
        learning_rate=0.05, 
        max_depth=5, 
        random_state=42,
        objective='reg:squarederror'
    )
    
    print("Training Model...")
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    preds = model.predict(X_test_scaled)
    
    # Evaluation
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    print("Model Evaluation:")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"R2 Score: {r2:.6f}")
    
    # Save Model
    joblib.dump(model, "model_artifacts/volatility_model.pkl")
    
    # Feature Importance Plot
    plt.figure(figsize=(10, 6))
    xgb.plot_importance(model)
    plt.title("Feature Importance")
    plt.savefig("model_artifacts/feature_importance.png")
    
    # Prediction vs Actual set (subset)
    plt.figure(figsize=(12, 6))
    plt.plot(y_test.values[:100], label="Actual Volatility")
    plt.plot(preds[:100], label="Predicted Volatility")
    plt.legend()
    plt.title("Actual vs Predicted Volatility (First 100 Test Samples)")
    plt.savefig("model_artifacts/prediction_plot.png")
    
    # Save Metrics
    with open("model_artifacts/metrics.txt", "w") as f:
        f.write(f"RMSE: {rmse}\n")
        f.write(f"MAE: {mae}\n")
        f.write(f"R2: {r2}\n")

if __name__ == "__main__":
    train()
