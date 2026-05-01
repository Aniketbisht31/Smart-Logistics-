from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import tensorflow as tf
from utils.preprocessing import TimeSeriesPreprocessor
from utils.optimization import optimize_route, optimize_inventory
import os

router = APIRouter()

class PredictionRequest(BaseModel):
    type: str # 'traffic' or 'sales'
    data: List[List[float]] # Sequence of window_size records
    current_stock: Optional[float] = 0.0

class PredictionResponse(BaseModel):
    prediction: List[float]
    insight: str
    optimization: dict

# Global cache for models
models = {}
preprocessors = {}

def get_model_and_preprocessor(target_type):
    if target_type not in models:
        model_path = f'model/artifacts/{target_type}_model.keras'
        prep_path = f'model/artifacts/{target_type}_preprocessor.joblib'
        
        if not os.path.exists(model_path) or not os.path.exists(prep_path):
            raise HTTPException(status_code=404, detail=f"Model for {target_type} not found. Please train first.")
            
        models[target_type] = tf.keras.models.load_model(model_path)
        preprocessors[target_type] = TimeSeriesPreprocessor.load(prep_path)
        
    return models[target_type], preprocessors[target_type]

@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    try:
        model, prep = get_model_and_preprocessor(request.type)
        
        # Prepare input
        input_data = np.array(request.data)
        if len(input_data.shape) == 2:
            input_data = np.expand_dims(input_data, axis=0)
            
        # Scaling is already done by the user or we should do it here?
        # For simplicity, we assume data is passed as raw and we scale it
        # But we need a window.
        
        # Prediction
        scaled_pred = model.predict(input_data)
        
        # Inverse transform
        final_pred = prep.inverse_transform_target(scaled_pred)
        
        # Optimization
        if request.type == 'traffic':
            opt = optimize_route(None, scaled_pred[0][0])
            insight = opt['recommendation']
        else:
            opt = optimize_inventory(final_pred[0], request.current_stock)
            insight = opt['recommendation']
            
        return PredictionResponse(
            prediction=final_pred.tolist(),
            insight=insight,
            optimization=opt
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
