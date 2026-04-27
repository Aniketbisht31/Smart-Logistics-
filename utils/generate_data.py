import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_traffic_data(days=365):
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(hours=i) for i in range(days * 24)]
    
    # Base congestion (sine wave for daily patterns)
    hour = np.array([d.hour for d in dates])
    day_of_week = np.array([d.weekday() for d in dates])
    
    # Traffic peaks at 8am and 6pm
    congestion = 0.5 + 0.4 * np.sin((hour - 8) * np.pi / 6)**2 + 0.3 * np.sin((hour - 18) * np.pi / 6)**2
    
    # Weekend reduction
    congestion *= np.where(day_of_week >= 5, 0.7, 1.0)
    
    # Random noise
    congestion += np.random.normal(0, 0.05, len(dates))
    congestion = np.clip(congestion, 0, 1)
    
    # Speed is inversely proportional to congestion
    speed = 100 * (1 - congestion) + np.random.normal(0, 2, len(dates))
    speed = np.clip(speed, 5, 120)
    
    df = pd.DataFrame({
        'timestamp': dates,
        'congestion_level': congestion,
        'avg_speed': speed
    })
    return df

def generate_sales_data(days=365):
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    # Weekly seasonality
    day_of_week = np.array([d.weekday() for d in dates])
    demand = 100 + 50 * np.sin(2 * np.pi * day_of_week / 7)
    
    # Annual seasonality
    day_of_year = np.array([d.timetuple().tm_yday for d in dates])
    demand += 30 * np.sin(2 * np.pi * day_of_year / 365)
    
    # Holiday spikes
    holidays = [1, 10, 50, 100, 200, 350] # Sample holiday indices
    for h in holidays:
        if h < len(dates):
            demand[h:h+3] += 80
            
    # Trend
    demand += np.linspace(0, 50, days)
    
    # Noise
    demand += np.random.normal(0, 10, days)
    demand = np.clip(demand, 10, 500)
    
    df = pd.DataFrame({
        'date': dates,
        'sales_volume': demand
    })
    return df

if __name__ == "__main__":
    os.makedirs('data/raw', exist_ok=True)
    
    traffic_df = generate_traffic_data()
    traffic_df.to_csv('data/raw/traffic_data.csv', index=False)
    print(f"Generated traffic data: {traffic_df.shape}")
    
    sales_df = generate_sales_data()
    sales_df.to_csv('data/raw/sales_data.csv', index=False)
    print(f"Generated sales data: {sales_df.shape}")
