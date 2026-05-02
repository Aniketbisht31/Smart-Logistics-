import requests
import json
import numpy as np

def test_traffic_prediction():
    url = "http://localhost:8000/api/v1/predict"
    # Dummy data: 24 hours of traffic features (6 features per hour)
    # Features: [congestion, speed, hour_sin, hour_cos, day_sin, day_cos]
    dummy_data = np.random.rand(24, 6).tolist()
    
    payload = {
        "type": "traffic",
        "data": dummy_data
    }
    
    try:
        response = requests.post(url, json=payload)
        print("Traffic Prediction Response:")
        print(json.dumps(response.json(), indent=2))
    except Exception as e:
        print(f"Error testing traffic API: {e}")

def test_sales_prediction():
    url = "http://localhost:8000/api/v1/predict"
    # Dummy data: 7 days of sales features (4 features per day)
    # Features: [sales, day_sin, day_cos, month]
    dummy_data = np.random.rand(7, 4).tolist()
    
    payload = {
        "type": "sales",
        "data": dummy_data,
        "current_stock": 100.0
    }
    
    try:
        response = requests.post(url, json=payload)
        print("\nSales Prediction Response:")
        print(json.dumps(response.json(), indent=2))
    except Exception as e:
        print(f"Error testing sales API: {e}")

if __name__ == "__main__":
    print("Ensure the API is running (uvicorn api.main:app) before running this test.")
    test_traffic_prediction()
    test_sales_prediction()
