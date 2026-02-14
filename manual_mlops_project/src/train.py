"""
Model Training Script - Manual MLOps Project
Phase B: Manual Model Registry
"""

import pandas as pd
import yaml
import joblib
import json
from pathlib import Path
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import subprocess


def load_config():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError("config.yaml is empty or incorrectly formatted")

    return config


def get_git_commit_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"]
        ).decode("ascii").strip()
    except:
        return "NOT_IN_GIT_REPO"


def initialize_registry():
    registry_path = Path("models/model_metadata.log")
    if not registry_path.exists():
        with open(registry_path, "w") as f:
            f.write("MODEL REGISTRY LOG\n")
            f.write(f"Created: {datetime.now()}\n")
            f.write("=" * 80 + "\n")


def main():
    config = load_config()
    initialize_registry()

    version = config["data"]["current_version"]
    processed_dir = Path(config["data"]["processed_dir"])
    train_path = processed_dir / f"{version}_train.csv"

    print("Loading training data...")
    df_train = pd.read_csv(train_path)

    target_col = config["features"]["target_column"]

    X_train = df_train.drop(columns=[target_col])
    y_train = df_train[target_col]

    print(f"Training samples: {len(df_train)}")
    print(f"Features: {list(X_train.columns)}")

    # Initialize model
    params = config["model_params"]

    model = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        random_state=params["random_state"],
        class_weight=params["class_weight"]
    )

    print("Training model...")
    model.fit(X_train, y_train)

    # Evaluate on training data
    y_pred = model.predict(X_train)

    accuracy = accuracy_score(y_train, y_pred)
    precision = precision_score(y_train, y_pred, zero_division=0)
    recall = recall_score(y_train, y_pred, zero_division=0)
    f1 = f1_score(y_train, y_pred, zero_division=0)

    print("Training complete.")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    # Save model
    models_dir = Path("models")
    model_path = models_dir / f"{version}_model.pkl"
    metadata_path = models_dir / f"{version}_metadata.json"

    joblib.dump(model, model_path)

    # Prepare metadata
    metadata = {
        "model_version": version,
        "training_date": str(datetime.now()),
        "algorithm": params["algorithm"],
        "hyperparameters": params,
        "data_version": f"{version}_train.csv",
        "num_training_samples": len(df_train),
        "git_commit_hash": get_git_commit_hash(),
        "metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1)
        }
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # Append to registry log
    registry_entry = (
        f"VERSION: {version}\n"
        f"Timestamp: {metadata['training_date']}\n"
        f"Model File: {model_path.name}\n"
        f"Data Used: {metadata['data_version']}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Precision: {precision:.4f}\n"
        f"Recall: {recall:.4f}\n"
        f"F1 Score: {f1:.4f}\n"
        f"Git Commit: {metadata['git_commit_hash']}\n"
    )

    with open("models/model_metadata.log", "a") as f:
        f.write(registry_entry)
        f.write("=" * 80 + "\n")

    print("Model saved.")
    print(f"Model file: {model_path}")
    print(f"Metadata file: {metadata_path}")
    print("Registry updated.")


if __name__ == "__main__":
    main()
