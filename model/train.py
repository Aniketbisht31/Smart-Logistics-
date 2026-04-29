import pandas as pd
import numpy as np
import mlflow
import mlflow.keras
from utils.preprocessing import TimeSeriesPreprocessor
from utils.feature_engineering import add_temporal_features
from model.lstm_model import build_lstm_model
import os
import argparse

def train_model(data_path, target_type='traffic', window_size=24, epochs=10, batch_size=32):
    # Set experiment name
    mlflow.set_experiment(f"SmartLogistics_{target_type}")
    
    with mlflow.start_run():
        # Load data
        df = pd.read_csv(data_path)
        
        if target_type == 'traffic':
            df = add_temporal_features(df, 'timestamp')
            feature_cols = ['congestion_level', 'avg_speed', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos']
            target_col = 'congestion_level'
        else:
            df = add_temporal_features(df, 'date')
            feature_cols = ['sales_volume', 'day_sin', 'day_cos', 'month']
            target_col = 'sales_volume'
            
        # Preprocess
        preprocessor = TimeSeriesPreprocessor(window_size=window_size, feature_cols=feature_cols, target_col=target_col)
        X, y = preprocessor.fit_transform(df)
        
        # Split data
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        # Build model
        model = build_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))
        
        # Log params
        mlflow.log_param("window_size", window_size)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("target_type", target_type)
        
        # Train
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            verbose=1
        )
        
        # Evaluate
        eval_results = model.evaluate(X_test, y_test)
        mlflow.log_metric("test_loss", eval_results[0])
        mlflow.log_metric("test_mae", eval_results[1])
        
        # Save preprocessor and model
        os.makedirs('model/artifacts', exist_ok=True)
        preprocessor.save(f'model/artifacts/{target_type}_preprocessor.joblib')
        model.save(f'model/artifacts/{target_type}_model.keras')
        
        # Log model with MLflow
        mlflow.keras.log_model(model, "model")
        
        print(f"Training completed for {target_type}. MAE: {eval_results[1]}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", type=str, default="traffic", choices=["traffic", "sales"])
    parser.add_argument("--epochs", type=str, default="5")
    args = parser.parse_args()
    
    if args.type == "traffic":
        train_model('data/raw/traffic_data.csv', target_type='traffic', epochs=int(args.epochs))
    else:
        train_model('data/raw/sales_data.csv', target_type='sales', epochs=int(args.epochs), window_size=7)
