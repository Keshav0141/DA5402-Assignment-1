"""
Monitoring Script - Manual MLOps Project
Phase D: Production Monitoring
"""

import pandas as pd
import yaml
import joblib
import json
from pathlib import Path
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def load_config():
    base_dir = Path(__file__).resolve().parent.parent
    config_path = base_dir / "config.yaml"

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    version = config["data"]["current_version"]

    base_dir = Path(__file__).resolve().parent.parent

    production_dir = base_dir / config["data"]["production_dir"]
    models_dir = base_dir / "models"


    production_path = production_dir / f"{version}_production.csv"
    model_path = models_dir / f"{version}_model.pkl"
    metadata_path = models_dir / f"{version}_metadata.json"

    print("Loading production data...")
    df_prod = pd.read_csv(production_path)

    target_col = config["features"]["target_column"]
    X_prod = df_prod.drop(columns=[target_col])
    y_prod = df_prod[target_col]

    print("Loading model and metadata...")
    model = joblib.load(model_path)

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    training_metrics = metadata["metrics"]

    print("Evaluating production performance...")
    y_pred = model.predict(X_prod)

    prod_accuracy = accuracy_score(y_prod, y_pred)
    prod_precision = precision_score(y_prod, y_pred, zero_division=0)
    prod_recall = recall_score(y_prod, y_pred, zero_division=0)
    prod_f1 = f1_score(y_prod, y_pred, zero_division=0)

    train_error = 1 - training_metrics["accuracy"]
    prod_error = 1 - prod_accuracy

    print("\n===== Performance Comparison =====")
    print(f"Training Accuracy:   {training_metrics['accuracy']:.4f}")
    print(f"Production Accuracy: {prod_accuracy:.4f}")
    print(f"Training Error Rate: {train_error:.4f}")
    print(f"Production Error Rate: {prod_error:.4f}")

    drift_detected = prod_error > config["monitoring"]["error_threshold"]

    results = {
        "timestamp": datetime.now().isoformat(),
        "model_version": version,
        "training_metrics": training_metrics,
        "production_metrics": {
            "accuracy": float(prod_accuracy),
            "precision": float(prod_precision),
            "recall": float(prod_recall),
            "f1_score": float(prod_f1),
            "error_rate": float(prod_error)
        },
        "drift_detected": drift_detected
    }

    with open("monitoring_results.json", "w") as f:
        json.dump(results, f, indent=2)

    if drift_detected:
        with open("RETRAIN_REQUIRED.flag", "w") as f:
            f.write(f"Drift detected at {datetime.now()}\n")
        print("\n⚠ Drift detected. Retraining recommended.")
    else:
        print("\nModel performance within acceptable threshold.")

    print("\nMonitoring complete.")
    print("Results saved to monitoring_results.json")


if __name__ == "__main__":
    main()
