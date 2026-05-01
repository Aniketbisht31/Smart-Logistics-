import numpy as np

def optimize_route(current_time, predicted_congestion):
    """
    Simulate route optimization. 
    If predicted congestion is high, suggest a delay or alternative.
    """
    threshold = 0.6
    if predicted_congestion > threshold:
        delay = int((predicted_congestion - threshold) * 10) # Delay in hours or units
        return {
            "status": "CONGESTED",
            "recommendation": f"Traffic is predicted to be heavy. Delay shipment by {delay} hours or use Route B.",
            "optimization_score": 0.85
        }
    else:
        return {
            "status": "CLEAR",
            "recommendation": "Optimal time for delivery. Proceed with Route A.",
            "optimization_score": 0.95
        }

def optimize_inventory(predicted_demand, current_stock):
    """
    Simulate inventory optimization.
    """
    buffer_ratio = 1.2 # 20% buffer
    required_stock = predicted_demand * buffer_ratio
    
    if required_stock > current_stock:
        adjustment = required_stock - current_stock
        return {
            "action": "RESTOCK",
            "quantity": round(adjustment, 2),
            "recommendation": f"Demand spike predicted. Increase stock by {round(adjustment, 2)} units.",
            "optimization_score": 0.90
        }
    else:
        return {
            "action": "MAINTAIN",
            "quantity": 0,
            "recommendation": "Current stock levels are sufficient for predicted demand.",
            "optimization_score": 0.92
        }

def detect_anomaly(value, mean, std):
    """
    Simple Z-score based anomaly detection.
    """
    z_score = (value - mean) / std
    if abs(z_score) > 3:
        return True, f"Anomaly Detected! Z-score: {round(z_score, 2)}"
    return False, "Normal pattern."
