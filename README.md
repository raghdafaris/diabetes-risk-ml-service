# Diabetes Risk Prediction API

**An imbalanced-classification model taken from experiment to a tested, containerised REST service.**

This project turns my research on [AdaBoost-SVM for imbalanced data](https://github.com/raghdafaris/adaboost-svm-imbalanced-data) into a production-style ML service. The service covers:
- a reproducible training pipeline that compares models with cross-validation and picks a decision threshold suited to the imbalanced data;
- a versioned model registry;
- a validated FastAPI service;
- automated tests, a Docker image, and CI that retrains, tests and smoke-tests the container on every push.

**Author:** [Raghda Al-Taei](https://www.linkedin.com/in/raghda-merry-al-taei-030738120)

> ⚠️ Educational project on a public dataset. Not a medical device and not for clinical decisions.

[![CI](https://github.com/raghdafaris/diabetes-risk-ml-service/actions/workflows/ci.yml/badge.svg)](https://github.com/raghdafaris/diabetes-risk-ml-service/actions/workflows/ci.yml)

---

## Architecture

```mermaid
flowchart LR
    A[data/pima.csv] --> B[train.py<br/>repeated stratified CV<br/>model selection by G-mean]
    B --> C[Threshold tuning<br/>on out-of-fold probabilities]
    C --> D[Calibrated final model]
    D --> E[(models/&lt;version&gt;/<br/>model.joblib + metadata.json)]
    E --> F[FastAPI service<br/>/predict · /predict/batch<br/>/model-info · /health]
    F --> G[Docker image]
    H[GitHub Actions] -->|lint · retrain · test · build · smoke test| G
```

## The ML problem

The [Pima Indians Diabetes dataset](https://archive.ics.uci.edu/) has 768 patients and 8 clinical measurements. **About 35% are positive**, so a model can look accurate while missing many positive cases. For screening, missing a positive (a false negative) is costly, so the model is judged on:
- **G-mean:** the geometric mean of sensitivity and specificity. It rewards catching positives without flooding users with false alarms.
- **Sensitivity (recall) and specificity**, plus ROC AUC.

**Data quality:** zeros in glucose, blood pressure, skin thickness, insulin and BMI are physiologically impossible, so they are treated as *missing* and median-imputed. Imputation is fitted inside each training fold, so no information leaks from the test fold.

## Model comparison

Repeated stratified 5-fold cross-validation (3 × 5 = 15 folds), default threshold:

| Model | G-mean | Sensitivity | Specificity | ROC AUC |
|---|---|---|---|---|
| Logistic regression (balanced) | 0.743 ± 0.034 | 0.720 | 0.770 | **0.836** |
| **Class-weighted SVM (RBF)** | **0.751 ± 0.029** | **0.772** | 0.732 | 0.827 |
| AdaBoost-SVM, weak RBF, balanced (from scratch) | 0.739 ± 0.034 | 0.719 | 0.764 | 0.808 |

**Selected model:** class-weighted SVM, which has the best G-mean and the best sensitivity. This matches the finding in my original research: on imbalanced data, simple class re-weighting is hard to beat, and boosting already-strong SVMs adds little.

**Decision threshold:** tuned to **0.37** (not 0.5) on out-of-fold calibrated probabilities.

| Out-of-fold metric at threshold 0.37 | Value |
|---|---|
| G-mean | 0.752 |
| Sensitivity | 0.761 |
| Specificity | 0.742 |
| Precision | 0.613 |
| ROC AUC | 0.822 |

The final model is wrapped in sigmoid calibration, so the API returns real probabilities rather than raw SVM scores.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness check and loaded model version |
| `GET` | `/model-info` | Model name, version, threshold, features and metrics |
| `POST` | `/predict` | Score one patient |
| `POST` | `/predict/batch` | Score up to 1,000 patients |

Interactive docs: `http://localhost:8000/docs`

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "pregnancies": 2, "glucose": 138, "blood_pressure": 62, "skin_thickness": 35,
  "insulin": 0, "bmi": 33.6, "diabetes_pedigree": 0.127, "age": 47
}'
```
```json
{"probability": 0.642, "label": "high_risk", "threshold": 0.37, "model_version": "20261205-213000"}
```
*(The exact probability depends on the trained model version.)*

**Input validation:** Pydantic rejects out-of-range values (for example age 3 or BMI 500), wrong types and unknown fields with a `422` error before the model is called.

## Run it

**With Docker**
```bash
docker build -t diabetes-risk-api .
docker run -p 8000:8000 diabetes-risk-api
```

**Locally**
```bash
pip install -r requirements-dev.txt
make train      # retrain and register a new model version
make test       # 22 tests: data, model, service and API
make serve      # http://localhost:8000/docs
```

## Engineering practices

- **Versioned model registry:** each training run writes `models/<timestamp>/` with the model and a `metadata.json` containing metrics, threshold, feature list, data SHA-256 and library versions. `models/LATEST` points to the version in use, and `MODEL_VERSION` can pin a specific one.
- **No training/serving skew:** one feature list and one preprocessing pipeline (`features.py`) are used by both training and the API. The API refuses to load a model trained on a different feature list.
- **Leak-free evaluation:** all preprocessing happens inside cross-validation folds.
- **Tests:** data loading, missing-value handling, the from-scratch AdaBoost-SVM (sklearn compatibility), a training quality gate (ROC AUC > 0.75), prediction behaviour (higher glucose means higher risk), input validation and every API endpoint.
- **CI (GitHub Actions):** lint (ruff), then retrain and run all tests, then build the Docker image and smoke-test the running container.
- **Container:** slim base image, non-root user, health check, and scikit-learn pinned to the training version.

## Project structure

```
src/riskmodel/
├── adaboost_svm.py   # AdaBoost-SVM from scratch (sklearn-compatible)
├── features.py       # feature list + shared preprocessing pipeline
├── train.py          # CV comparison, threshold tuning, calibration, registry
├── registry.py       # load a model version + metadata
├── schemas.py        # Pydantic request/response models
├── service.py        # prediction logic (framework-independent)
└── api.py            # FastAPI app
tests/                # pytest suite
models/               # versioned model artifacts
Dockerfile · Makefile · .github/workflows/ci.yml
```

**Tools:** Python · scikit-learn · FastAPI · Pydantic · pytest · Docker · GitHub Actions
