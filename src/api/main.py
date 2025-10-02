from __future__ import annotations

import joblib
import numpy as np
from fastapi import FastAPI

from ..config import MODEL_NAME, MODELS_DIR
from .schemas import WineFeatures

app = FastAPI(title="Mini Exp Platform — Baseline API")


# Load trained pipeline
MODEL_PATH = MODELS_DIR / f"{MODEL_NAME}.joblib"
_bundle = joblib.load(MODEL_PATH)
model = _bundle["model"]
feature_columns = _bundle["feature_columns"]
metadata = _bundle["metadata"]


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "metrics": metadata.get("metrics", {})}


@app.post("/predict")
def predict(x: WineFeatures):
    # Construct feature vector in the exact training order
    row = {
        "fixed acidity": x.fixed_acidity,
        "volatile acidity": x.volatile_acidity,
        "citric acid": x.citric_acid,
        "residual sugar": x.residual_sugar,
        "chlorides": x.chlorides,
        "free sulfur dioxide": x.free_sulfur_dioxide,
        "total sulfur dioxide": x.total_sulfur_dioxide,
        "density": x.density,
        "ph": x.ph,
        "sulphates": x.sulphates,
        "alcohol": x.alcohol,
        "type_white": x.type_white,
    }
    # Align to feature_columns
    sample = np.array([[row.get(col, 0.0) for col in feature_columns]])
    prob = float(model.predict_proba(sample)[0][1])
    pred = int(prob >= 0.5)
    return {"prediction": pred, "probability": prob}
