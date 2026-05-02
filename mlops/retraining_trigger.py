import os
import subprocess
import pandas as pd
from datetime import datetime

def check_for_retraining(data_path, model_path, threshold_days=7):
    """
    Check if the model needs retraining based on data freshness or drift (simulated).
    """
    if not os.path.exists(model_path):
        return True
        
    model_time = datetime.fromtimestamp(os.path.getmtime(model_path))
    current_time = datetime.now()
    
    # If model is older than threshold, retrain
    if (current_time - model_time).days >= threshold_days:
        return True
        
    return False

def trigger_retraining(target_type):
    print(f"Triggering retraining for {target_type}...")
    cmd = f"python model/train.py --type {target_type} --epochs 2"
    subprocess.run(cmd, shell=True)
    print(f"Retraining completed for {target_type}.")

if __name__ == "__main__":
    # Check traffic model
    if check_for_retraining('data/raw/traffic_data.csv', 'model/artifacts/traffic_model.keras'):
        trigger_retraining('traffic')
        
    # Check sales model
    if check_for_retraining('data/raw/sales_data.csv', 'model/artifacts/sales_model.keras'):
        trigger_retraining('sales')
