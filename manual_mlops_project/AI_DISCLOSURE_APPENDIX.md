# AI Disclosure Appendix

**Course:** DA5402 – Manual MLOps Challenge  
**Student Name:** Aryan Prasad  
**Date:** February 14, 2026  
**Assignment:** A1 – The "Manual" MLOps Challenge  

---

## 1. Declaration of AI Tool Usage

I used **ChatGPT (OpenAI)** as an AI assistant during the completion of this assignment. This disclosure provides transparency about the nature and scope of AI involvement in my work.

AI was used for scaffolding, debugging, syntax clarification, and structural refinement. All architectural decisions, versioning strategy, monitoring logic, and reflective analysis were implemented and understood by me.

---

## 2. Tool Information

**AI Tool Used:** ChatGPT (OpenAI)  
**Access Method:** Web interface  
**Usage Period:** February 12–14, 2026  
**Primary Purpose:** Code scaffolding, debugging assistance, and structural guidance  

---

## 3. Nature of AI Assistance

AI assistance was used for:

- Generating FastAPI endpoint boilerplate  
- Reviewing sklearn usage patterns  
- Debugging Python errors (e.g., path resolution issues)  
- Improving file path robustness using `Path(__file__)`  
- Structuring smoke tests  
- Refining documentation formatting  

AI was not used to bypass the assignment’s manual MLOps objective.

---

## 4. Core Design Decisions Made Independently

### 4.1 Data Versioning Strategy

- Used chronological split (7000 training / 3000 production) to simulate temporal drift.
- Implemented manual file-based versioning (`v1`, `v2`, etc.).
- Designed `manifest.txt` to track dataset lineage.

**Rationale:** Real-world production systems encounter future data distributions, not random splits. Manual logging demonstrates fragility and highlights the need for automation.

---

### 4.2 Model Registry Design

- Saved models per version (`vX_model.pkl`)
- Saved metadata per version (`vX_metadata.json`)
- Captured Git commit hash for reproducibility
- Stored config snapshot inside metadata

**Rationale:** Full reproducibility requires code version + data version + configuration snapshot.

---

### 4.3 Hyperparameter and Model Choices

- Selected `RandomForestClassifier`
- Used `class_weight="balanced"` due to severe class imbalance (~97% vs 3%)
- Chose reasonable depth and estimator count to prevent overfitting

These decisions were based on understanding of the dataset and model behavior.

---

### 4.4 Monitoring & Drift Detection

- Compared production metrics to training baseline
- Used error-rate threshold for drift detection
- Created `RETRAIN_REQUIRED.flag` to simulate manual retraining trigger
- Logged monitoring output as `monitoring_results.json`

**Rationale:** Manual monitoring highlights how reactive and fragile non-automated systems can be.

---

## 5. Integrity in Data & Metrics

All metrics reported are genuine outputs from actual model execution.

Example (from monitoring results):

- Training Accuracy: 0.9871  
- Production Accuracy: 0.9873  
- Observed recall degradation on minority class  

No synthetic metrics were generated.

No monitoring logs were fabricated.

All logs contain real timestamps and actual outputs.

---

## 6. “Explaining the Why” – Demonstrated Understanding

I can independently explain:

- Why chronological split better simulates deployment drift  
- Why class imbalance requires weighted training  
- Why Git commit hash ensures reproducibility  
- Why configuration snapshots prevent configuration drift  
- Why manual versioning is fragile compared to DVC  
- Why monitoring should compare error rate rather than accuracy alone  

All implementation choices reflect conceptual understanding rather than blind code generation.

---

## 7. Compliance with Assignment Constraints

I confirm that:

- No automated MLOps tools (MLflow, DVC, Airflow, etc.) were used  
- Manual versioning and logging were implemented as required  
- No fabricated metrics were reported  
- AI assistance did not replace independent reasoning  

---

## 8. Reflection on AI Usage

AI accelerated development by assisting with syntax and debugging. However:

- Versioning logic  
- Monitoring strategy  
- Reproducibility design  
- Drift detection reasoning  
- Reflective analysis  

were independently designed and understood.

AI functioned as a development assistant, not as a substitute for conceptual thinking.

---

## 9. Academic Honesty Statement

I affirm that:

- All core architectural decisions are my own  
- All metrics reflect actual execution results  
- I understand every design choice made in this project  
- This disclosure is complete and accurate  

---

**Signature:** Aryan Prasad 
**Date:** February 14, 2026  

---

**End of AI Disclosure Appendix**
