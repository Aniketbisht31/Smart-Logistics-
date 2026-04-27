import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

class TimeSeriesPreprocessor:
    def __init__(self, window_size=24, feature_cols=None, target_col=None):
        self.window_size = window_size
        self.feature_cols = feature_cols
        self.target_col = target_col
        self.scaler = MinMaxScaler()
        
    def fit_transform(self, df):
        data = df[self.feature_cols].values
        scaled_data = self.scaler.fit_transform(data)
        
        X, y = [], []
        for i in range(len(scaled_data) - self.window_size):
            X.append(scaled_data[i:i + self.window_size])
            # Target is the next value of the target column
            target_idx = self.feature_cols.index(self.target_col)
            y.append(scaled_data[i + self.window_size, target_idx])
            
        return np.array(X), np.array(y)

    def transform_single(self, sequence):
        """Transform a single window of data for prediction"""
        return self.scaler.transform(sequence)

    def inverse_transform_target(self, scaled_val):
        """Inverse transform the predicted value"""
        # This is tricky because scaler was fit on all features
        # We need to create a dummy array to inverse transform
        dummy = np.zeros((len(scaled_val), len(self.feature_cols)))
        target_idx = self.feature_cols.index(self.target_col)
        dummy[:, target_idx] = scaled_val.flatten()
        return self.scaler.inverse_transform(dummy)[:, target_idx]

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)

def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])
    return np.array(X), np.array(y)
