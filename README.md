# Manual MLOps Project

**Course:** DA5402 – Manual MLOps Challenge  
**Student Name:** Aryan Prasad  
**Roll No:** DA25M007

**Date:** February 14, 2026  
**Assignment:** A1 – The "Manual" MLOps Challenge

---

## 1. Project Objective

This project implements a complete manual MLOps lifecycle for a Predictive Maintenance system using only:

- Python
- Git
- CSV files
- FastAPI

**No automated MLOps tools** (DVC, MLflow, Airflow, Kubernetes, etc.) were used, as explicitly prohibited in the assignment guidelines.

The objective is to manually simulate:

- Data versioning
- Model registry
- Deployment tracking
- Monitoring and drift detection
- Reproducibility

---

## 2. Dataset

**Dataset used:**  
AI4I 2020 Predictive Maintenance Dataset (UCI Repository)

**Simulation approach:**

- First 7,000 records → Training data
- Last 3,000 records → Production simulation
- Chronological split used to simulate time-series drift

---

## 3. Repository Structure

The repository strictly follows the required directory structure:

```
manual_mlops_project/
│
├── .gitignore
├── AI_DISCLOSURE_APPENDIX.md
├── Report.md
├── config.yaml
├── requirements.txt
├── deployment_log.csv
├── monitoring_results.json
├── production_predictions.csv
├── Video Recording .md
│
├── data/
│   ├── raw/
│   │   └── ai4i2020.csv
│   │
│   ├── processed/
│   │   ├── v1_train.csv
│   │   ├── v2_train.csv
│   │   └── eda/
│   │       ├── v1_class_distribution.png
│   │       ├── v1_correlation_heatmap.png
│   │       └── ...
│   │
│   ├── production/
│   │   ├── v1_production.csv
│   │   └── v2_production.csv
│   │
│   └── manifest.txt
│
├── models/
│   ├── model_metadata.log
│   ├── v1_model.pkl
│   ├── v1_metadata.json
│   ├── v1_scaler.pkl
│   ├── v1_encoders.pkl
│   ├── v2_model.pkl
│   └── ...
│
└── src/
    ├── data_prep.py
    ├── train.py
    ├── inference.py
    ├── smoke_test.py
    └── monitor.py
```

This ensures reproducibility and traceability between:

- Data versions
- Model versions
- Deployment state

---

## 4. Environment Setup

### Step 1: Install Python

Python 3.9+ recommended.

### Step 2: Install Dependencies

From the project root:

```bash
pip install -r requirements.txt
```

---

## 5. Full Execution Workflow

The pipeline must be run in the following order.

### Phase A – Data Preparation & Manual Versioning

**Run:**

```bash
python src/data_prep.py
```

**This script:**

- Loads raw dataset
- Performs feature engineering
- Splits data chronologically
- Saves:
  - `data/processed/vX_train.csv`
  - `data/production/vX_production.csv`
- Logs transformation details in `data/manifest.txt`
- Generates EDA artifacts

**This satisfies:**

- Manual Data Versioning requirement
- Data lineage tracking

### Phase B – Model Training & Manual Registry

**Run:**

```bash
python src/train.py
```

**This script:**

- Reads `current_version` from `config.yaml`
- Loads corresponding versioned training data
- Trains RandomForest model
- Saves:
  - `vX_model.pkl`
  - `vX_metadata.json`
  - Preprocessing artifacts
- Captures Git commit hash
- Logs metadata in `model_metadata.log`

**This satisfies:**

- Manual Model Registry requirement
- Reproducibility constraint

### Phase C – Deployment (FastAPI)

**Run:**

```bash
python src/inference.py
```

**Open browser:**

```
http://localhost:5000/docs
```

**API Endpoints:**

- `/health`
- `/predict`
- `/predict_batch`

**Deployment behavior:**

- Loads model version defined in `config.yaml`
- Logs active model version in `deployment_log.csv`
- Logs prediction outputs in `production_predictions.csv`

**This satisfies:**

- API Wrapper requirement
- Deployment logging requirement

### Smoke Testing

With API running in one terminal:

```bash
python src/smoke_test.py
```

**Verifies:**

- Server health
- Valid prediction
- Error handling

This satisfies the Testing requirement.

### Phase D – Monitoring & Drift Detection

Stop API if necessary, then run:

```bash
python src/monitor.py
```

**This script:**

- Loads production dataset
- Applies same preprocessing
- Compares training vs production metrics
- Computes production error rate
- Flags drift if threshold exceeded

**Output:**

- `monitoring_results.json`
- Optional retraining flag

**This satisfies:**

- Drift simulation requirement
- Manual monitoring requirement

---

## 6. Configuration Management

All paths, hyperparameters, and versions are defined in:

```
config.yaml
```

**Key principles:**

- There are no hardcoded file paths inside training or inference scripts
- If `config.yaml` is removed, the pipeline fails — demonstrating proper configuration isolation
- Changing `n_estimators` in config and re-running training updates the model without editing code

This satisfies the **"Zero-Hardcoding"** grading requirement.

---

## 7. Reproducibility

Reproducibility is enforced via:

- Versioned datasets
- Versioned models
- Metadata files
- Git commit tracking
- Config snapshot storage

**A peer can reproduce the model by:**

1. Using the same `config.yaml`
2. Running `data_prep.py`
3. Running `train.py`

This satisfies the **Reproducibility Check** requirement.

---

## 8. Monitoring Logic

Monitoring compares:

- Training metrics
- Production metrics

**If:**

```
Production Error Rate > Threshold (config.yaml)
```

**Then:**

- Retraining is triggered manually
- Version updated in config
- API restarted

This demonstrates manual drift handling.

---

## 9. AI Ethics Compliance

An AI Disclosure Appendix is included as required by the Code of Conduct.

**Key points:**

- AI used only for scaffolding and debugging
- Core versioning logic implemented manually
- No automated MLOps tools used
- No fabricated metrics generated

---

## 10. Summary of Full Pipeline

The complete lifecycle is:

1. **Data Versioning**
2. **Model Training**
3. **Deployment**
4. **Smoke Testing**
5. **Monitoring**
6. **Manual Retraining**

This manual implementation highlights:

- Fragility of file-based versioning
- Difficulty in tracking active model version
- Need for immutable model registry
- Importance of automated monitoring

---
# Video Recording for this assigment 
Video : [Assigment 1](https://drive.google.com/file/d/1GICptUJlQZRnW5yfHxQZfRND7-rlaoeQ/view)

**End of README**

[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/DVcrdKOW)
