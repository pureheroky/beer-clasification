from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI

from src.api.schemas import BeerRecipeInput, PredictionResponse
from src.config import load_config, project_root


app = FastAPI(
    title="Beer Style Classification API",
    description="Predict beer style from recipe-level brewing characteristics.",
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_artifacts():
    root = project_root()
    config = load_config(root / "config.yaml")
    model = joblib.load(root / config["artifacts"]["model_path"])
    metadata_path = root / config["artifacts"]["metadata_path"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return config, model, metadata


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metadata")
def metadata() -> dict:
    _, _, model_metadata = get_artifacts()
    return model_metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: BeerRecipeInput) -> PredictionResponse:
    config, model, metadata = get_artifacts()
    features = config["features"]["numeric"]
    row = pd.DataFrame([payload.model_dump()])[features]
    predicted_style = str(model.predict(row)[0])

    probability = None
    top_predictions = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(row)[0]
        classes = model.classes_
        ranked = sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)[:5]
        probability = float(ranked[0][1])
        top_predictions = [{str(label): float(prob)} for label, prob in ranked]

    return PredictionResponse(
        style_name=predicted_style,
        probability=probability,
        top_predictions=top_predictions,
    )
