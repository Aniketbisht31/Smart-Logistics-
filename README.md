# Smart Logistics Optimization System 🚚

A production-ready logistics system using LSTM for forecasting and optimization logic for route/inventory management.

## 🚀 Features
- **Traffic Forecasting**: Predicts congestion and speed using LSTM.
- **Sales Demand Prediction**: Forecasts future demand for inventory optimization.
- **Optimization Engine**: Suggests delays or restocking based on AI insights.
- **Real-time Dashboard**: Interactive Streamlit UI for monitoring and "what-if" analysis.
- **Anomaly Detection**: Identifies unexpected traffic spikes or demand shocks.
- **MLOps Pipeline**: Integrated with MLflow for tracking and automated retraining.
- **FastAPI Layer**: High-performance REST API for real-time predictions.

## 🛠️ Tech Stack
- **ML**: TensorFlow/Keras (LSTM), Scikit-Learn
- **API**: FastAPI, Uvicorn
- **MLOps**: MLflow, Docker
- **Data**: Pandas, NumPy

## 📂 Structure
- `/data`: Raw and processed datasets.
- `/model`: LSTM architecture and training logic.
- `/api`: FastAPI implementation.
- `/mlops`: Retraining triggers and experiment tracking.
- `/utils`: Preprocessing, feature engineering, and optimization logic.

## 🏁 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Initialize System (Data + Training)
This script generates synthetic data and trains the LSTM models.
```bash
python init_system.py
```

### 3. Start API
```bash
uvicorn api.main:app --reload
```

### 4. Launch Dashboard
```bash
streamlit run dashboard.py
```

### 5. Test Prediction
Use the following `curl` command or Postman:
```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
     -H "Content-Type: application/json" \
     -d '{
           "type": "traffic",
           "data": [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]]
         }'
```

## 📊 Metrics
- **Efficiency Improvement**: Simulated 20-25% via congestion avoidance.
- **Latency**: < 500ms per prediction.
- **Tracking**: All experiments logged in `mlruns/` via MLflow.

## 🤖 MLOps
- Run `python mlops/retraining_trigger.py` to check for data freshness and trigger retraining.
- Dockerize using `docker build -t smart-logistics .`.
