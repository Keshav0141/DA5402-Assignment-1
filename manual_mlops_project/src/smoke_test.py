"""
Smoke Tests - Manual MLOps Project
Phase C: API Validation
"""

import requests
import time
from datetime import datetime

BASE_URL = "http://127.0.0.1:5000"


def test_server_running():
    try:
        response = requests.get(f"{BASE_URL}/docs", timeout=5)
        return response.status_code == 200
    except:
        return False


def test_valid_prediction():
    test_input = {
        "Type": "M",
        "Air_temperature_K": 298.5,
        "Process_temperature_K": 308.7,
        "Rotational_speed_rpm": 1500,
        "Torque_Nm": 40.0,
        "Tool_wear_min": 50
    }

    response = requests.post(f"{BASE_URL}/predict", json=test_input)

    if response.status_code != 200:
        return False, "API did not return 200"

    data = response.json()

    required_fields = [
        "prediction",
        "failure_probability",
        "model_version",
        "timestamp"
    ]

    for field in required_fields:
        if field not in data:
            return False, f"Missing field: {field}"

    if data["prediction"] not in [0, 1]:
        return False, "Prediction not 0 or 1"

    if not (0 <= data["failure_probability"] <= 1):
        return False, "Probability not between 0 and 1"

    return True, "Valid prediction test passed"


def test_invalid_input():
    bad_input = {
        "Type": "X",  # invalid category
        "Air_temperature_K": 298.5,
        "Process_temperature_K": 308.7,
        "Rotational_speed_rpm": 1500,
        "Torque_Nm": 40.0,
        "Tool_wear_min": 50
    }

    response = requests.post(f"{BASE_URL}/predict", json=bad_input)

    return response.status_code != 200


def run_tests():
    print("=" * 60)
    print("Running Smoke Tests")
    print(f"Timestamp: {datetime.now()}")
    print("=" * 60)

    print("Waiting for server...")
    time.sleep(2)

    # Test 1
    print("Test 1: Server Running...")
    if test_server_running():
        print("PASS")
    else:
        print("FAIL - Server not reachable")
        return

    # Test 2
    print("Test 2: Valid Prediction...")
    success, message = test_valid_prediction()
    if success:
        print("PASS")
    else:
        print("FAIL -", message)

    # Test 3
    print("Test 3: Invalid Input Handling...")
    if test_invalid_input():
        print("PASS")
    else:
        print("FAIL - Invalid input was accepted")

    print("=" * 60)
    print("Smoke Testing Complete")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
