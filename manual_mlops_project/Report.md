# Manual MLOps Challenge – Post-Mortem Report

**Course:** DA5402 – Manual MLOps Challenge  
**Assignment:** A1 – The "Manual" MLOps Challenge  
**Student Name:** Aryan Prasad
**Date:** February 14, 2026  

---

## 1. What was the most difficult part of managing data versions manually?

The most difficult part of managing data versions manually was maintaining reliable and reproducible data lineage without automation. Every transformation required manual file naming (e.g., `v1_train.csv`, `v2_train.csv`) and explicit logging in `manifest.txt`. There was no automated enforcement ensuring that the correct input produced the correct output.

This introduced multiple fragile points:

- Forgetting to update `manifest.txt` breaks lineage.
- Accidentally overwriting a file silently destroys history.
- File naming conventions become the only source of truth.
- There is no built-in validation that the dataset has not been modified.

Unlike tools such as DVC, which hash datasets and track dependencies automatically, this manual approach depends entirely on human discipline. The difficulty was not writing the code — it was ensuring consistency and avoiding silent mistakes.

---

## 2. How did you ensure that the model in production was the same one you evaluated during training?

I implemented a structured reproducibility approach based on explicit version control.

### Versioned Artifacts
Each model was saved with a version tag:
- `v1_model.pkl`
- `v2_model.pkl`

Each version also had a corresponding metadata file:
- `v1_metadata.json`
- `v2_metadata.json`

### Metadata Tracking
Each metadata file contains:
- Model version
- Training metrics
- Git commit hash
- Data version used
- Hyperparameters
- Snapshot of `config.yaml`

### Config-Driven Deployment
The inference API loads the model based on `current_version` defined in `config.yaml`. Changing this value changes which model is served.

### Deployment Logging
Every time the API starts, it logs:
- Model version
- Git commit
- Training accuracy

This ensures alignment between:
- Code version  
- Data version  
- Model artifact  
- Production deployment  

By combining versioned artifacts with configuration control, I ensured that the deployed model matches the evaluated model.

---

## 3. How did you ensure that `train.py` always used the correct data version specified in `config.yaml`?

The training script does not hardcode file names. Instead:

- `current_version` is defined inside `config.yaml`
- The training data path is dynamically constructed using that version
- Example: `data/processed/{version}_train.csv`

This ensures that:
- Changing the version in `config.yaml` automatically switches training data
- No Python code needs to be modified when switching versions
- The pipeline is configuration-driven

I verified this by switching from `v1` to `v2` in `config.yaml` and rerunning the entire pipeline. The new model artifacts were generated correctly under the updated version without modifying the script.

This confirms that configuration fully controls execution.

---

## 4. Based on this experience, what are the top three features you would want in an automated MLOps tool?

After implementing everything manually, three features became clearly essential.

### 1. Immutable Model Registry
Manual file-based versioning allows overwriting artifacts. A proper model registry should:
- Assign unique identifiers to each model
- Prevent accidental overwrites
- Track lifecycle states such as staging and production

An automated registry (e.g., MLflow) would simplify model tracking and eliminate ambiguity.

---

### 2. Content-Addressable Data Versioning
Manual CSV versioning depends on naming discipline. A system like DVC:
- Hashes datasets automatically
- Tracks dependencies between data and models
- Prevents silent corruption or modification

This removes reliance on manual logging and reduces human error.

---

### 3. Automated Monitoring and Alerting
The monitoring script must be manually executed. A proper system should:
- Continuously monitor performance metrics
- Detect drift automatically
- Trigger retraining pipelines
- Provide dashboards and alerts

Manual monitoring is reactive. Automation enables proactive maintenance.

---

## 5. Describe the "breakdown" you experienced when trying to track which model version was currently serving requests.

The breakdown occurred when determining which model version the API was actually serving.

The API loads the model based on `current_version` in `config.yaml`. However:

- A model file could be manually replaced.
- `config.yaml` could be changed without retraining.
- Deployment logs could become outdated.
- There is no enforcement preventing mismatch between config and actual model artifact.

This means the system trusts the file system entirely. There is no verification that the served model truly matches the evaluated version.

This fragility highlights the need for:
- Centralized model registry
- Immutable version IDs
- Deployment state enforcement

Manual systems depend on careful coordination. Automated systems enforce correctness.

---

## 6. How would an automated Model Registry have made Phase B easier?

An automated Model Registry would improve Phase B in several ways.

### Automatic Version Assignment
Models would receive unique, immutable IDs instead of relying on manual naming.

### Built-In Metadata Tracking
Training metrics, hyperparameters, and artifacts would be logged automatically.

### Lifecycle Management
Models could transition between:
- Staging
- Production
- Archived

### Deployment Enforcement
The serving system would reference a registry entry rather than raw file paths, eliminating ambiguity.

In contrast, the manual system depends entirely on naming discipline and file structure. A registry replaces discipline with enforcement.

---

## 7. Final Reflection

Implementing MLOps manually revealed that automation is not a convenience but a necessity.

Manual systems:
- Depend heavily on human discipline
- Are prone to silent failures
- Provide no structural guarantees
- Lack atomic version control
- Require constant vigilance

Through this process, I gained a deeper understanding of:

- Data lineage complexity  
- Reproducibility requirements  
- Deployment fragility  
- Monitoring limitations  

The experience made the value of professional MLOps tools immediately clear. Experiencing the pain of manual systems provides genuine appreciation for automation.

---

**End of Report**
