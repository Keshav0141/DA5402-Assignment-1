"""
Inference API - Manual MLOps Project
Phase C: Manual Deployment
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import yaml
import joblib
import json
from pathlib import Path
from datetime import datetime
import uvicorn
import csv
import webbrowser


app = FastAPI(title="Predictive Maintenance API")

model = None
scaler = None
encoders = None
metadata = None
config = None


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def load_artifacts():
    global model, scaler, encoders, metadata, config

    config = load_config()
    version = config["data"]["current_version"]

    models_dir = Path("models")

    model = joblib.load(models_dir / f"{version}_model.pkl")
    scaler = joblib.load(models_dir / f"{version}_scaler.pkl")
    encoders = joblib.load(models_dir / f"{version}_encoders.pkl")

    with open(models_dir / f"{version}_metadata.json", "r") as f:
        metadata = json.load(f)

    print(f"Loaded model version: {version}")


def log_deployment():
    log_path = Path(config["monitoring"]["log_path"])
    file_exists = log_path.exists()

    entry = {
        "timestamp": datetime.now().isoformat(),
        "model_version": metadata["model_version"],
        "git_commit": metadata["git_commit_hash"],
        "training_accuracy": metadata["metrics"]["accuracy"]
    }

    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=entry.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(entry)


def log_prediction(input_data, prediction, probability):
    log_path = Path(config["monitoring"]["production_log_path"])
    file_exists = log_path.exists()

    entry = {
        "timestamp": datetime.now().isoformat(),
        "prediction": prediction,
        "probability": probability,
        **input_data
    }

    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=entry.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(entry)


class PredictionInput(BaseModel):
    Type: str
    Air_temperature_K: float
    Process_temperature_K: float
    Rotational_speed_rpm: float
    Torque_Nm: float
    Tool_wear_min: float


@app.on_event("startup")
async def startup_event():
    load_artifacts()
    log_deployment()

    url = f"http://127.0.0.1:{config['deployment']['port']}/docs"
    webbrowser.open(url)

    print(f"API Ready. Swagger opened at {url}")



@app.post("/predict")
async def predict(input_data: PredictionInput):

    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        version = config["data"]["current_version"]

        input_dict = {
            "Type": input_data.Type,
            "Air temperature [K]": input_data.Air_temperature_K,
            "Process temperature [K]": input_data.Process_temperature_K,
            "Rotational speed [rpm]": input_data.Rotational_speed_rpm,
            "Torque [Nm]": input_data.Torque_Nm,
            "Tool wear [min]": input_data.Tool_wear_min
        }

        df = pd.DataFrame([input_dict])

        # Encode categorical
        for col in config["features"]["categorical_columns"]:
            df[col] = encoders[col].transform(df[col])

        # Scale numerical
        num_cols = config["features"]["numerical_columns"]
        df[num_cols] = scaler.transform(df[num_cols])

        # Predict probability
        prob = float(model.predict_proba(df)[0][1])

        # Apply threshold
        threshold = config["deployment"]["threshold"]
        prediction = 1 if prob >= threshold else 0

        log_prediction(input_dict, prediction, prob)

        return {
            "prediction": prediction,
            "failure_probability": prob,
            "model_version": metadata["model_version"],
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    config = load_config()
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=config["deployment"]["port"],
        reload=False
    )
