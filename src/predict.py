import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.data_prep import EXPECTED_FEATURES

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "artifacts" / "model.pkl")))
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # el modele yetcharja marra wa7da waqt el demarrage
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            ml_models["pipeline"] = pickle.load(f)
    yield
    ml_models.clear()

app = FastAPI(title="War Room Real Estate Pricing API", lifespan=lifespan)

class HousingFeatures(BaseModel):
    MedInc: float = Field(..., gt=0, examples=[8.3252])
    HouseAge: float = Field(..., ge=0, examples=[41.0])
    AveRooms: float = Field(..., gt=0, examples=[6.9841])
    AveBedrms: float = Field(..., gt=0, examples=[1.0238])
    Population: float = Field(..., gt=0, examples=[322.0])
    AveOccup: float = Field(..., gt=0, examples=[2.5556])
    Latitude: float = Field(..., ge=-90, le=90, examples=[37.88])
    Longitude: float = Field(..., ge=-180, le=180, examples=[-122.23])

@app.get("/health")
def health_check():
    if "pipeline" not in ml_models:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model_loaded": True, "model_path": str(MODEL_PATH)}

@app.post("/predict")
def predict_price(features: HousingFeatures):
    if "pipeline" not in ml_models:
        raise HTTPException(status_code=503, detail="Model not loaded")
    df = pd.DataFrame([features.model_dump()])[EXPECTED_FEATURES]
    value = float(ml_models["pipeline"].predict(df)[0])
    return {"predicted_house_value": round(value, 4),
            "estimated_price_usd": round(value * 100000, 2),
            "currency_unit": "100k USD",
            "model_version": "xgboost-pipeline-v1"}
