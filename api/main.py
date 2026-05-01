from fastapi import FastAPI
from api.routes.predict import router as predict_router

app = FastAPI(
    title="Smart Logistics Optimization System",
    description="LSTM-based forecasting and logistics optimization API",
    version="1.0.0"
)

app.include_router(predict_router, prefix="/api/v1")

@app.get("/")
async def root():
    return {"message": "Welcome to Smart Logistics Optimization System"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
