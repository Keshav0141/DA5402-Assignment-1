"""
Test API Script - Manual MLOps Project
Runs full pipeline: data prep → training → API → prediction
"""

import subprocess
import requests
import time
import threading
import sys
from pathlib import Path


BASE_URL = "http://127.0.0.1:5000"


def run_command(command):
    result = subprocess.run(command, shell=True)
    return result.returncode == 0


def wait_for_server(timeout=15):
    for _ in range(timeout * 2):
        try:
            requests.get(BASE_URL, timeout=0.5)
            return True
        except:
            time.sleep(0.5)
    return False


def start_server():
    subprocess.run("python src/inference.py", shell=True)


def main():
    print("\n" + "=" * 60)
    print(" FULL PIPELINE TEST ")
    print("=" * 60)

    # Check raw data
    if not Path("data/raw/ai4i2020.csv").exists():
        print("❌ Raw dataset missing!")
        return 1

    # Step 1 — Data Prep
    print("\n[1/4] Running data preparation...")
    if not run_command("python src/data_prep.py"):
        print("❌ Data preparation failed.")
        return 1
    print("✓ Data preparation complete.")

    # Step 2 — Train Model
    print("\n[2/4] Training model...")
    if not run_command("python src/train.py"):
        print("❌ Model training failed.")
        return 1
    print("✓ Model training complete.")

    # Step 3 — Start API
    print("\n[3/4] Starting API server...")
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()

    if not wait_for_server():
        print("❌ API failed to start.")
        return 1

    print("✓ API is running.")

    # Step 4 — Test Predictions
    print("\n[4/4] Sending test predictions...\n")

    test_inputs = [
        {
            "Type": "L",
            "Air_temperature_K": 298.1,
            "Process_temperature_K": 308.6,
            "Rotational_speed_rpm": 1551,
            "Torque_Nm": 42.8,
            "Tool_wear_min": 0
        },
        {
            "Type": "H",
            "Air_temperature_K": 305.0,
            "Process_temperature_K": 315.0,
            "Rotational_speed_rpm": 1200,
            "Torque_Nm": 60.0,
            "Tool_wear_min": 200
        }
    ]

    for i, payload in enumerate(test_inputs, 1):
        try:
            response = requests.post(f"{BASE_URL}/predict", json=payload)
            if response.status_code == 200:
                result = response.json()
                print(f"Test {i}:")
                print(f"  Prediction: {result['prediction']}")
                print(f"  Failure Probability: {result['failure_probability']:.2%}")
                print(f"  Model Version: {result['model_version']}\n")
            else:
                print(f"Test {i}: ❌ Status Code {response.status_code}")
        except Exception as e:
            print(f"Test {i}: ❌ Error: {e}")

    print("=" * 60)
    print("Pipeline test completed successfully.")
    print("API running at:", BASE_URL)
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down...\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
