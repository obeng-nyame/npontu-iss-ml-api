import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Npontu ISS ML Inference API", version="1.0.0")
pipeline = joblib.load("model.joblib")

class PredictionRequest(BaseModel):
    features: list[float] = Field(..., min_length=30, max_length=30)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictionRequest):
    try:
        X = np.array(req.features, dtype=float).reshape(1, -1)
        pred = int(pipeline.predict(X)[0])
        prob = float(pipeline.predict_proba(X)[0][1])
        return {"prediction": pred, "probability_benign": round(prob, 4)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))