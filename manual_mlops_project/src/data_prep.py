"""
Data Preparation Script - Manual MLOps Project
Phase A: Data Versioning, EDA, and Feature Engineering
"""

import pandas as pd
import yaml
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from datetime import datetime


def load_config():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError("config.yaml is empty or incorrectly formatted")

    return config


def initialize_manifest():
    manifest_path = Path("data/manifest.txt")
    if not manifest_path.exists():
        with open(manifest_path, "w") as f:
            f.write("DATA VERSIONING MANIFEST\n")
            f.write(f"Created: {datetime.now()}\n")
            f.write("=" * 80 + "\n")


def log_manifest(entry: str):
    manifest_path = Path("data/manifest.txt")
    with open(manifest_path, "a") as f:
        f.write(entry + "\n")
        f.write("=" * 80 + "\n")


def run_eda(df, config, version, processed_dir):
    print("Running EDA...")

    eda_dir = processed_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)

    target_col = config["features"]["target_column"]
    numerical_cols = config["features"]["numerical_columns"]

    # Summary Statistics
    df.describe().to_csv(eda_dir / f"{version}_summary_stats.csv")

    # Class Distribution
    plt.figure()
    df[target_col].value_counts().plot(kind="bar")
    plt.title("Class Distribution")
    plt.xlabel("Machine Failure")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(eda_dir / f"{version}_class_distribution.png")
    plt.close()

    # Correlation Heatmap
    plt.figure(figsize=(8, 6))
    corr_matrix = df[numerical_cols + [target_col]].corr()
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(eda_dir / f"{version}_correlation_heatmap.png")
    plt.close()

    print("EDA artifacts saved.")


def main():
    config = load_config()
    initialize_manifest()

    raw_path = Path(config["data"]["raw_path"])
    processed_dir = Path(config["data"]["processed_dir"])
    production_dir = Path(config["data"]["production_dir"])
    version = config["data"]["current_version"]

    processed_dir.mkdir(parents=True, exist_ok=True)
    production_dir.mkdir(parents=True, exist_ok=True)

    print("Loading raw data...")
    df = pd.read_csv(raw_path)

    # Drop unwanted columns
    df = df.drop(columns=config["features"]["columns_to_drop"], errors="ignore")

    # Run EDA on cleaned raw data
    run_eda(df, config, version, processed_dir)

    # Chronological split
    train_size = config["data"]["train_split"]
    test_size = config["data"]["test_split"]

    df_train = df.iloc[:train_size].copy()
    df_prod = df.iloc[train_size:train_size + test_size].copy()

    # Encode categorical columns
    encoders = {}
    for col in config["features"]["categorical_columns"]:
        le = LabelEncoder()
        df_train[col] = le.fit_transform(df_train[col])
        df_prod[col] = le.transform(df_prod[col])
        encoders[col] = le

    # Scale numerical columns
    scaler = StandardScaler()
    num_cols = config["features"]["numerical_columns"]

    df_train[num_cols] = scaler.fit_transform(df_train[num_cols])
    df_prod[num_cols] = scaler.transform(df_prod[num_cols])

    # Save processed datasets
    train_path = processed_dir / f"{version}_train.csv"
    prod_path = production_dir / f"{version}_production.csv"

    df_train.to_csv(train_path, index=False)
    df_prod.to_csv(prod_path, index=False)

    # Save preprocessing artifacts
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    encoders_path = models_dir / f"{version}_encoders.pkl"
    scaler_path = models_dir / f"{version}_scaler.pkl"

    joblib.dump(encoders, encoders_path)
    joblib.dump(scaler, scaler_path)

    # Log manifest
    log_entry = (
        f"VERSION: {version}\n"
        f"Timestamp: {datetime.now()}\n"
        f"Input File: {raw_path}\n"
        f"Train Output: {train_path}\n"
        f"Production Output: {prod_path}\n"
        f"Artifacts: {encoders_path.name}, {scaler_path.name}"
    )

    log_manifest(log_entry)

    print("Data preparation complete.")
    print(f"Train saved: {train_path}")
    print(f"Production saved: {prod_path}")


if __name__ == "__main__":
    main()
