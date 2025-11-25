from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import numpy as np
import joblib
from pathlib import Path

app = FastAPI()

# -------- CORS Configuration --------
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------- Mercedes Models --------
MERCEDES_MODELS = {
    "c_300": "C 300 Sedan",
    "e_350": "E 350 Sedan",
    "glc_300": "GLC 300 SUV",
    "gle_350": "GLE 350 SUV",
}

# -------- Mercedes REAL ENGINE SPECS --------
MERCEDES_SPECS = {
    "c_300":  {"horsepower": 255, "torque": 295, "weight": 3650, "drag": 0.23, "engine_L": 2.0, "epa": 29},
    "e_350":  {"horsepower": 255, "torque": 273, "weight": 3900, "drag": 0.27, "engine_L": 2.0, "epa": 26},
    "glc_300":{"horsepower": 255, "torque": 273, "weight": 4100, "drag": 0.30, "engine_L": 2.0, "epa": 25},
    "gle_350":{"horsepower": 255, "torque": 273, "weight": 4800, "drag": 0.33, "engine_L": 2.0, "epa": 22},
}


# -------- Load Models --------
MODELS_DIR = Path("models")
MODELS = {}

for model_id in MERCEDES_MODELS:
    path = MODELS_DIR / f"{model_id}.pkl"
    if not path.exists():
        raise RuntimeError(f"Missing model file: {path}")
    MODELS[model_id] = joblib.load(path)

print("Loaded models:", list(MODELS.keys()))

# -------- Request Schemas --------
class FuelData(BaseModel):
    model_name: str
    distance: float
    fuel_used: float
    fuel_price: Optional[float] = None

class CompareRequest(BaseModel):
    model_a: str
    model_b: str
    distance: float
    fuel_used: float
    fuel_price: float


# ========== ROUTES ==========

@app.get("/")
def root():
    return {"message": "FuelBud backend running 🚀"}


# -------- Predict Route --------
@app.post("/predict")
def predict(data: FuelData):

    if data.model_name not in MERCEDES_MODELS:
        raise HTTPException(400, "Invalid Mercedes model")

    model = MODELS[data.model_name]
    specs = MERCEDES_SPECS[data.model_name]

    X = np.array([[
    data.distance,
    data.fuel_used,
    specs["horsepower"],
    specs["torque"],
    specs["weight"],
    specs["drag"],
    specs["engine_L"],
    specs["epa"]  # <-- ADD THIS
    ]])


    predicted_mpg = float(model.predict(X)[0])
    fuel_cost = (data.fuel_price or 3.50) * data.fuel_used

    return {
        "model_name": data.model_name,
        "model_display_name": MERCEDES_MODELS[data.model_name],
        "predicted_mpg": predicted_mpg,
        "base_mpg": predicted_mpg * 0.85,
        "fuel_cost": fuel_cost,
    }


# -------- Compare Route --------
@app.post("/compare")
def compare_models(req: CompareRequest):

    for mid in (req.model_a, req.model_b):
        if mid not in MERCEDES_MODELS:
            raise HTTPException(status_code=400, detail=f"Invalid model: {mid}")

    results = {}

    for mid in (req.model_a, req.model_b):
        model = MODELS[mid]
        specs = MERCEDES_SPECS[mid]

        X = np.array([[
            req.distance,
            req.fuel_used,
            specs["horsepower"],
            specs["torque"],
            specs["weight"],
            specs["drag"],
            specs["engine_L"], 
            specs["epa"]
        ]])

        mpg = float(model.predict(X)[0])
        cost = (req.fuel_price * req.distance) / max(mpg, 0.1)

        results[mid] = {
            "model_name": mid,
            "model_display_name": MERCEDES_MODELS[mid],
            "predicted_mpg": mpg,
            "trip_cost": cost,
        }

    a = results[req.model_a]
    b = results[req.model_b]

    better = a if a["trip_cost"] < b["trip_cost"] else b
    worse = b if better is a else a

    savings = worse["trip_cost"] - better["trip_cost"]

    return {
        "model_a": a,
        "model_b": b,
        "recommended_model": better["model_name"],
        "recommended_model_display": better["model_display_name"],
        "ai_reason": (
            f"{better['model_display_name']} costs ${better['trip_cost']:.2f} "
            f"vs ${worse['trip_cost']:.2f}, saving ${savings:.2f} this trip."
        ),
    }

