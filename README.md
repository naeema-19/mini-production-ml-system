
# Mini Production ML System: Real-Time Credit Card Fraud Detection

An end-to-end, production-oriented machine learning system for real-time credit card fraud detection using the ULB/Worldline credit card transaction dataset.

The project demonstrates temporal data splitting, leakage auditing, baseline comparison, cost-sensitive LightGBM modelling, REST API deployment, batch inference, performance benchmarking, input validation, graceful degradation and drift monitoring.

Developed as part of the Machine Learning Model Engineering assignment at BITS Pilani WILP.

---

## 1. Project Highlights

| Metric | Held-out Test Results |
|---|---:|
| PR-AUC | **0.7381** |
| PR-AUC 95% Bootstrap CI | 0.6241–0.8497 |
| ROC-AUC | 0.9634 |
| Precision | 46.51% |
| Recall | 76.92% |
| F1-score | 0.5797 |
| Estimated Business Cost | EUR 2,148.10 |
| Cost Reduction vs. Approve-All | **69.1%** |
| Sequential HTTP p99 Latency | **7.6 ms** |
| Offline Batch Throughput | **14,957 records/s** |
| Automated Tests | **25/25 passed** |
| Robustness Scenarios | **19/19 handled** |

The final model is selected based on estimated business cost rather than classification accuracy alone.

---

## 2. System Architecture

```mermaid
flowchart TD
    A[Credit Card Dataset] --> B[Data Validation and Temporal Split]
    B --> C[Training-only Preprocessing]
    C --> D[Baseline Models]
    C --> E[LightGBM Training]
    D --> F[Model Evaluation]
    E --> F
    F --> G[Cost-sensitive Threshold Selection]
    G --> H[Versioned Model Artifacts]
    H --> I[FastAPI Service]
    H --> J[Batch Scoring CLI]
    K[Incoming Transactions] --> L[Pydantic Validation]
    L --> I
    I --> M[Optimized Model Inference]
    I --> N[Fallback Rule]
    M --> O[APPROVE / REVIEW / BLOCK]
    N --> O
    I --> P[Runtime Metrics]
    I --> Q[Optional Prediction Logs]
    Q --> R[Drift Monitoring]
    R --> S[Proposed Retraining Workflow]
```

---

## 3. Dataset and Data Engineering

The project uses the publicly available ULB/Worldline credit card fraud detection dataset.

### Original Dataset

- Total transactions: 284,807
- Fraudulent transactions: 492
- Original fraud prevalence: approximately 0.173%
- Input features: Time, Amount and V1–V28
- Target variable: Class
- Class 0: legitimate transaction
- Class 1: fraudulent transaction

### Temporal Data Split

| Dataset | Transactions | Fraudulent Transactions |
|---|---:|---:|
| Training | 198,648 | 366 |
| Validation | 42,719 | 56 |
| Test | 42,724 | 52 |
| Total | 284,091 | 474 |

A total of 716 exact duplicate rows were removed from the training partition, including 18 fraudulent records. Validation and test partitions were preserved.

### Leakage Prevention

- Chronological train, validation and test partitions.
- Preprocessing fitted exclusively on training data.
- Training-only duplicate removal.
- Transaction identifier overlap checks.
- Temporal ordering verification.
- Validation-only threshold selection.
- Held-out test data reserved for final evaluation.
- Ground-truth labels excluded from serving inputs.

The supplied PCA features are treated as fixed upstream representations. Their original transformation process cannot be independently audited using the published dataset.

---

## 4. Model Development

The following approaches are evaluated:

- Dummy baseline
- Interpretable V14 threshold rule
- Logistic regression
- Class-weighted logistic regression
- Cost-sensitive LightGBM

### Final Model

| Parameter | Value |
|---|---|
| Algorithm | LightGBM |
| Model Version | fraud-lgbm-20261124-83ea9941 |
| Training Date | 24 November 2026 |
| Positive Class Weight | 23.3 |
| Number of Leaves | 31 |
| Minimum Child Samples | 50 |
| Learning Rate | 0.05 |
| Selected Boosting Iterations | 1,179 |
| Decision Threshold | 0.003581721942548003 |
| Block Threshold | 0.9145022771284541 |

The model outputs a fraud score. Although the API field is named `fraud_probability`, the score should not be interpreted as a calibrated probability.

### Confusion Matrix

At the cost-sensitive decision threshold:

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 42,626 | 46 |
| Fraud | 12 | 40 |

---

## 5. Cost-Sensitive Decision Policy

The business cost model assumes:

- False negative cost: transaction amount + EUR 15
- False positive cost: EUR 5

The primary decision threshold is selected by minimizing the estimated cost on the validation partition.

### Business Cost Comparison

| Approach | Estimated Test Cost |
|---|---:|
| Approve all transactions | EUR 6,948.88 |
| V14 rule baseline | Approximately EUR 3,961 |
| Logistic regression | Approximately EUR 2,865 |
| Weighted logistic regression | Approximately EUR 2,965 |
| Final LightGBM | **EUR 2,148.10** |

The final model reduces estimated fraud-related costs by approximately 69.1% compared with approving all transactions.

These figures are estimates under the specified cost assumptions, not measured financial savings from a live banking deployment.

### Three-Tier Decision System

| Decision | Score Range | Transactions | Actual Frauds |
|---|---|---:|---:|
| BLOCK | p >= 0.9145 | 40 | 37 |
| REVIEW | 0.0036 <= p < 0.9145 | 46 | 3 |
| APPROVE | p < 0.0036 | 42,638 | 12 |

Thresholds are rounded in this table for readability. The service uses the full-precision values stored in the model artifacts.

The REVIEW-only workload is approximately 10.8 transactions per 10,000 transactions. The combined BLOCK and REVIEW workload is approximately 20.1 per 10,000 transactions.

---

## 6. Repository Structure

```text
mini-production-ml-system/
├── README.md
├── requirements.txt
├── Makefile
├── Dockerfile
├── pytest.ini
├── data/
│   └── splits/
├── artifacts/
│   ├── fraud_pipeline.joblib
│   ├── model_metadata.json
│   ├── reference_profile.json
│   └── baseline_logreg.joblib
├── src/
│   ├── config.py
│   ├── data_pipeline.py
│   ├── features.py
│   ├── baselines.py
│   ├── train.py
│   └── evaluate.py
├── serving/
│   ├── app.py
│   ├── schemas.py
│   ├── model_service.py
│   ├── fast_path.py
│   ├── predict_batch.py
│   ├── benchmark.py
│   └── robustness_check.py
├── monitoring/
│   ├── drift.py
│   └── simulate_drift.py
├── tests/
│   └── test_service.py
├── report/
│   ├── build_report.py
│   ├── make_figures.py
│   └── appendix/
│       ├── appendix.json
│       └── updated/
└── reports/
    └── figures/
```

The original dataset is downloaded by the data pipeline and is not committed to GitHub due to its size.

---

## 7. Installation and Setup

### Requirements

- Python 3.11 or later
- Tested using Python 3.13
- Git
- Internet access for the initial dataset download
- Docker (optional)

### Clone the Repository

```bash
git clone https://github.com/naeema-19/mini-production-ml-system.git
cd mini-production-ml-system
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Prepare the Dataset

```bash
python -m src.data_pipeline
```

The pipeline downloads the dataset, verifies its SHA-256 checksum, validates the data, creates temporal partitions and performs leakage checks.

If automatic downloading is unavailable, download `creditcard.csv` from:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the file inside the `data/` directory.

### Train the Models

```bash
python -m src.train
```

This trains the baseline and LightGBM models, selects decision thresholds and generates model artifacts and evaluation results.

Retraining may generate a new model version and slightly different results depending on the execution environment.

Alternatively, on systems with Make installed:

```bash
make all
```

---

## 8. REST API Deployment

Start the FastAPI application:

```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

Interactive Swagger documentation:

http://127.0.0.1:8000/docs

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Service readiness and model availability |
| GET | /metadata | Model version, decision threshold, schema and evaluation metrics |
| GET | /metrics | Runtime counters and latency percentiles |
| POST | /predict | Single transaction inference |
| POST | /predict/batch | Batch transaction inference |

### Input Contract

- `transaction_id`: transaction identifier
- `Time`: non-negative transaction time
- `Amount`: transaction amount between 0 and 1,000,000
- `V1`–`V28`: anonymized PCA features

Missing PCA feature values are imputed using training medians and reported through warnings, subject to the configured missing-value limit of 10.

Invalid types, unknown fields, non-finite values, negative amounts and oversized batches are rejected with structured HTTP 422 responses.

### Generate a Reproducible Prediction Request

The following command creates a request using a fraudulent transaction from the held-out test partition:

```bash
python -c "import pandas as pd,json; d=pd.read_parquet('data/splits/test.parquet'); r=d[d['Class']==1].iloc[0]; p={'transaction_id':'tx_fraud_demo_001','Time':float(r['Time']),'Amount':float(r['Amount'])}; p.update({f'V{i}':float(r[f'V{i}']) for i in range(1,29)}); print(json.dumps(p,indent=2))"
```

Copy the generated JSON into the Swagger `POST /predict` request editor and execute it.

### Verified Prediction Response

The following response was obtained during local verification on 3 December 2026:

```json
{
  "transaction_id": "tx_fraud_demo_001",
  "fraud_probability": 0.9999563821224148,
  "is_fraud": true,
  "decision": "BLOCK",
  "threshold": 0.003581721942548003,
  "scorer": "model",
  "model_version": "fraud-lgbm-20261124-83ea9941",
  "warnings": []
}
```

The reported server processing time for this individual request was 19.184 ms.

### Structured Validation Errors

Submitting a negative transaction amount returns HTTP 422.

Example verified response:

```json
{
  "error": "invalid_payload",
  "detail": [
    {
      "loc": ["body", "Amount"],
      "msg": "Input should be greater than or equal to 0",
      "type": "greater_than_equal"
    }
  ],
  "request_id": "c1d7493c3c9e"
}
```

### Graceful Degradation

If the primary model fails, the service falls back to an interpretable V14 threshold rule.

In degraded mode:

- The scorer is identified as `fallback_rule`.
- The health endpoint reports degraded status.
- Automatic blocking is disabled.
- Fallback usage is recorded through operational metrics.

To simulate model failure in PowerShell:

```powershell
$env:SIMULATE_MODEL_FAILURE = "1"
uvicorn serving.app:app --port 8000
```

Remove the setting before restarting normal serving:

```powershell
Remove-Item Env:SIMULATE_MODEL_FAILURE
```

### Optional Configuration

| Environment Variable | Purpose |
|---|---|
| SIMULATE_MODEL_FAILURE | Simulate primary model failure |
| PRED_LOG_PATH | Enable prediction logging |
| USE_FAST_PATH | Set to 0 to disable optimized inference |

### Docker Deployment (Optional)

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

---

## 9. Batch Inference

### Offline Batch CLI

```bash
python -m serving.predict_batch --input data/splits/unseen_sample.csv --output outputs/scored.csv
```

The batch CLI produces transaction identifiers, fraud scores, classifications and scorer information.

Invalid records are retained and tagged as `rejected_invalid_input`.

### HTTP Batch Inference

The `/predict/batch` endpoint accepts multiple transactions in one request.

During functional verification, three held-out transactions were submitted together.

| Transaction | Fraud Score | Decision |
|---|---:|---|
| tx_batch_001 | 3.8542e-7 | APPROVE |
| tx_batch_002 | 3.4748e-8 | APPROVE |
| tx_batch_003 | 0.99995638 | BLOCK |

All three classifications matched their ground-truth labels.

- Batch latency: 32.350 ms
- Total server request processing time: 41.667 ms

These are individual functional demonstration measurements, not formal performance benchmark results.

---

## 10. Performance Benchmarking

Run the benchmark:

```bash
python -m serving.benchmark
```

Generated results:

```text
reports/benchmark_results.json
```

### Sequential HTTP Benchmark

| Metric | Result |
|---|---:|
| Requests | 2,000 |
| Errors | 0 |
| p50 Latency | 5.3 ms |
| p95 Latency | 6.7 ms |
| p99 Latency | 7.6 ms |
| Throughput | Approximately 166 requests/s |

### Concurrent HTTP Benchmark

| Concurrency | Throughput | p99 Latency |
|---|---:|---:|
| 1 | Approximately 166 req/s | 8.4 ms |
| 8 | Approximately 136 req/s | 104.1 ms |
| 32 | Approximately 137 req/s | 375.4 ms |

### Batch Throughput

| Inference Mode | Throughput |
|---|---:|
| Offline batch inference | 14,957 records/s |
| HTTP batch inference | 4,334 records/s |

### Performance Limitations

The sequential benchmark satisfies the proposed 50 ms p99 latency target.

However, concurrency levels of 8 and 32 exceed the target because the measured single-worker deployment becomes saturated and requests accumulate in the queue.

Potential production improvements include:

- Multiple serving workers.
- Horizontal replica scaling.
- Load balancing.
- Request backpressure.
- Micro-batching.
- Capacity planning based on measured utilization.

Scaling efficiency must be verified through additional load testing.

---

## 11. Automated Testing and Robustness

Run the automated tests:

```bash
python -m pytest -q
```

Final verified test result:

```text
25 passed, 1 warning in 27.98s
```

The warning relates to a Starlette TestClient dependency deprecation and does not represent a failed test.

Test coverage includes schema validation, leakage checks, artifact integrity, API behaviour and fallback handling.

Run the robustness checks:

```bash
python -m serving.robustness_check
```

All 19 evaluated edge-case scenarios were handled.

Generated results:

```text
reports/robustness_results.json
```

---

## 12. Drift Monitoring

The monitoring implementation uses:

- Population Stability Index (PSI)
- Kolmogorov–Smirnov (KS) statistics
- Feature distribution monitoring
- Fraud score distribution monitoring
- Missing-value monitoring
- Delayed-label performance evaluation

### Proposed Monitoring Thresholds

| Signal | Proposed Action |
|---|---|
| PSI >= 0.10 | Warning |
| PSI >= 0.25 | Drift alert |
| Feature missing rate > 5% | Investigate data quality |
| HTTP 422 rate > 1% | Investigate upstream input quality |
| p99 latency > 50 ms for 5 minutes | Operational alert |
| HTTP 5xx rate > 0.5% | Operational alert |
| Fallback traffic detected | Investigate model availability |

These thresholds describe the proposed production monitoring policy. They do not imply that a live alerting infrastructure has been deployed.

### Simulate Drift

```bash
python -m monitoring.simulate_drift
```

### Evaluate a New Data Window

```bash
python -m monitoring.drift --input data/splits/test.parquet
```

Generated results:

```text
reports/drift_results.json
```

The proposed retraining workflow includes drift investigation, delayed-label evaluation, candidate retraining, validation, shadow deployment and controlled model promotion.

---

## 13. Live API Verification

Local functional verification was completed on 3 December 2026 using the final trained model artifacts.

| Verification | Result |
|---|---|
| Service health | HTTP 200 |
| Model metadata | HTTP 200 |
| Single prediction | Correct BLOCK decision |
| Negative amount validation | HTTP 422 |
| Batch prediction | Three correct classifications |
| Runtime metrics | HTTP 200 |
| Model version consistency | Verified |
| Decision threshold consistency | Verified |

### Service Health

![Service Health](report/appendix/updated/01_health.png)

### Model Metadata

![Model Metadata](report/appendix/updated/02_metadata.png)

### Successful Transaction Prediction

![Prediction Response](report/appendix/updated/03_prediction_success.png)

### Input Validation

![Validation Error](report/appendix/updated/04_validation_error.png)

### Batch Prediction

![Batch Prediction](report/appendix/updated/05_batch_prediction.png)

### Runtime Observability

![Runtime Metrics](report/appendix/updated/06_metrics.png)

The operational metrics snapshot recorded:

- Two prediction requests
- Four scored records
- Zero fallback records
- Zero model errors
- One intentional HTTP 422 validation response

These functional checks demonstrate the implemented production-oriented capabilities in a local deployment environment. They do not constitute certification of production readiness.

---

## 14. Reproducing the Evaluation and PDF Report

Generate the evaluation artifacts:

```bash
python -m src.data_pipeline
python -m src.train
python -m pytest -q
python -m serving.benchmark
python -m serving.robustness_check
python -m monitoring.simulate_drift
python -m report.make_figures
```

The benchmark manages its own serving process. Stop any conflicting local API server before benchmarking.

Generate the assignment report:

```bash
python -m report.build_report --name "Your Name" --student-id "YOUR_STUDENT_ID" --repo-url "https://github.com/naeema-19/mini-production-ml-system"
```

The report generator combines the generated evaluation results, figures and appendix configuration into a PDF.

The included appendix screenshots document the verified model version from the assignment submission. If the model is retrained, the screenshots and accompanying metadata should be updated before presenting the report as evidence of the new model.

---

## 15. Limitations and Future Improvements

- The dataset represents a limited historical transaction period.
- Original PCA transformations cannot be independently reconstructed.
- Fraud labels may be delayed in real-world environments.
- Model scores are not calibrated probabilities.
- The estimated business cost depends on assumed cost parameters.
- Concurrent workloads exceed the proposed latency target in the measured single-worker deployment.
- Drift thresholds require validation against operational data.
- Production authentication, authorization and infrastructure hardening require further development.
- Retraining and model promotion are proposed workflows rather than a fully automated production pipeline.

Future improvements could include probability calibration, expanded temporal validation, distributed serving, automated retraining, model registry integration and production-grade monitoring.

---

## 16. Technologies Used

- Python
- pandas
- NumPy
- scikit-learn
- LightGBM
- FastAPI
- Pydantic
- Uvicorn
- SciPy
- pytest
- ReportLab
- Docker (optional)

---

## 17. Dataset and References

Dataset:

ULB Machine Learning Group / Worldline Credit Card Fraud Detection Dataset.

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Reference:

A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification," IEEE Symposium Series on Computational Intelligence, 2015.

Dataset licence: Database Contents License (DbCL), as listed by the dataset provider.

Framework documentation:

- https://scikit-learn.org/
- https://lightgbm.readthedocs.io/
- https://fastapi.tiangolo.com/
- https://docs.pydantic.dev/
- https://docs.pytest.org/

---

## 18. Author

**Naeema Ziyad**

BITS Pilani — Work Integrated Learning Programmes (WILP)

Machine Learning Model Engineering

Assignment Submission: 3 December 2026

GitHub Repository:

https://github.com/naeema-19/mini-production-ml-system
