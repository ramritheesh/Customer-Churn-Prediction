# Customer Churn Prediction & Retention Intelligence Dashboard

An interactive machine learning application and multi-page Streamlit dashboard built on the IBM Telco Customer Churn dataset (`7,043` records) to explore churn patterns, benchmark classification models, score individual or batch customer profiles, and inspect feature drivers.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Visualizations-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)
[![Tests](https://img.shields.io/badge/Tests-14%20Passed-10B981)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Problem Statement

Retaining existing subscription customers is significantly less costly than acquiring new ones, yet customer success teams often lack visibility into which contract, tenure, service, and billing combinations indicate elevated churn risk. This project implements a leakage-safe tabular ML pipeline and a 6-page Streamlit interface for exploratory analysis, single-customer risk scoring, batch CSV scoring, and model comparison.

---

## Key Features

- **Data Ingestion & Cleaning (`src/data_loader.py`, `src/preprocessing.py`):** Validates expected columns and converts blank/malformed `TotalCharges` entries cleanly without leaking test statistics.
- **Leakage-Safe Preprocessing & Benchmarking (`src/train.py`):** Performs an 80/20 stratified split (`random_state=42`: `5,634` train / `1,409` test) and wraps `SimpleImputer`, `StandardScaler`, and `OneHotEncoder(handle_unknown="ignore")` inside each candidate `Pipeline` across Logistic Regression, Random Forest, and XGBoost.
- **Explainability (`src/explainability.py`, `src/predict.py`):** Computes model-agnostic permutation importance (`scoring="roc_auc"`) and maps individual predicted probabilities into configurable risk tiers (`Low Risk < 0.30`, `Medium Risk 0.30–0.60`, `High Risk >= 0.60`) with retention recommendations.
- **6-Page Streamlit Application (`app.py`, `pages/`):**
  1. Executive Overview (`pages/1_Executive_Overview.py`)
  2. Customer Explorer (`pages/2_Customer_Explorer.py`)
  3. Individual Churn Prediction (`pages/3_Churn_Prediction.py`)
  4. Batch Prediction CSV Scoring (`pages/4_Batch_Prediction.py`)
  5. Model Performance Comparison (`pages/5_Model_Performance.py`)
  6. About & Methodology (`pages/6_About_Methodology.py`)

---

## Dashboard Screenshots

### Application Home & Executive Overview
![Application Home](docs/screenshots/home.png)
![Executive Overview](docs/screenshots/exceutive-overview.png)

### Customer Explorer & Individual Prediction
![Customer Explorer](docs/screenshots/customer-explorer.png)
![Churn Prediction](docs/screenshots/churn-prediction.png)

### Batch Scoring, Model Performance & Methodology
![Batch Prediction](docs/screenshots/batch-prediction.png)
![Model Performance](docs/screenshots/model-performance.png)
![About and Methodology](docs/screenshots/methodology.png)

---

## Dataset, Training & Evaluation Results

- **Dataset:** IBM Telco Customer Churn (`data/raw/Telco-Customer-Churn.csv`), `7,043` records (`26.54%` historical churn rate), `19` input features (`3` numerical: `tenure`, `MonthlyCharges`, `TotalCharges`; `16` categorical service/contract/billing attributes), target `Churn` (`Yes`/`No`).
- **Evaluation Methodology (`src/train.py`, `src/evaluate.py`):** 5-fold Stratified Cross-Validation on the training set (`N=5,634`), followed by evaluation on the held-out test set (`N=1,409`) at decision threshold `0.50`.

### Recorded Model Comparison (`reports/model_metrics.json`)

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | CV ROC-AUC (Mean ± Std) | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **Random Forest** | **0.7488** | **0.5174** | **0.7941** | **0.6266** | **0.8438** | **0.8468 (±0.0110)** | **Selected Champion** |
| XGBoost | 0.7473 | 0.5155 | 0.7995 | 0.6268 | 0.8436 | 0.8461 (±0.0124) | Candidate |
| Logistic Regression | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8417 | 0.8459 (±0.0124) | Candidate |

**Selected Random Forest Confusion Matrix (`N=1,409`):** `TN = 758`, `FP = 277`, `FN = 77`, `TP = 297`.

---

## Technology Stack & Project Structure

- **Language & ML:** Python `3.11+`, pandas, NumPy, scikit-learn, XGBoost, Joblib
- **UI & Visualization:** Streamlit, Plotly
- **Quality:** Pytest, Ruff

```text
Customer-Churn-Prediction/
├── app.py                              # Streamlit entry point
├── pages/                              # 6 Streamlit dashboard pages
├── src/
│   ├── data_loader.py                  # Raw CSV loading, validation, synthetic fallback
│   ├── preprocessing.py                # Cleaning, ColumnTransformer, stratified split
│   ├── train.py                        # 3-model training, 5-fold CV, artifact export
│   ├── evaluate.py                     # Test metrics, ROC/PR curve data
│   ├── explainability.py               # Permutation & feature importance utilities
│   ├── predict.py                      # Single and batch scoring + risk tiers
│   └── ui_utils.py                     # Shared Streamlit styling & helpers
├── data/
│   ├── raw/Telco-Customer-Churn.csv    # Original IBM Telco dataset
│   └── processed/                      # train.csv, test.csv
├── models/best_churn_pipeline.joblib   # Serialized champion pipeline
├── reports/model_metrics.json          # Recorded CV & test comparison metrics
├── docs/screenshots/                   # Dashboard screenshots (note: exceutive-overview.png)
├── tests/                              # 14 Pytest unit tests
├── pyproject.toml                      # Ruff configuration
├── requirements.txt                    # Project dependencies
└── LICENSE                             # MIT License
```

---

## Installation & Usage

### 1. Setup Virtual Environment
```bash
git clone https://github.com/ramritheesh/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboard
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (typically `http://localhost:8501`).

### 3. Optional: Retrain & Regenerate Artifacts
```bash
python src/train.py
```

---

## Testing & Code Quality

Verified locally in a clean Python `3.11.4` virtual environment installed from `requirements.txt`:

```bash
pytest -v tests/
ruff check .
```
- **Observed Results:**
  - `pytest -v tests/`: **14 passed** (`test_data_validation.py`, `test_predictions.py`, `test_preprocessing.py`), validating unseen categorical handling, batch column validation, DataFrame immutability, target encoding, and leakage-safe preprocessing.
  - `ruff check .`: **All checks passed!**

---

## Limitations & Known Issues

- **Joblib / Scikit-Learn Version Skew:** `models/best_churn_pipeline.joblib` was serialized with `scikit-learn 1.9.1`, whereas `requirements.txt` constrains `scikit-learn>=1.3.0,<1.6.0` (installing `1.5.2`). Running inference or `pytest` emits `InconsistentVersionWarning`; run `python src/train.py` in your local environment to re-serialize the model under your installed scikit-learn version.
- **No Automated CI Workflow:** `.github/workflows/` is not yet configured in this repository.
- **Static Historical Dataset:** The IBM Telco dataset (`7,043` rows) is a fixed historical snapshot; predictive associations are correlational rather than causal, and human review is required before retention actions.
- **Unused Package in Requirements:** `shap>=0.43.0` is listed in `requirements.txt`, but `shap` is not imported or used in the application; explainability in `src/explainability.py` uses permutation importance, model feature importances/coefficients, and Telco domain heuristics.
- **Screenshot Filename Typo:** The Executive Overview screenshot file on disk is named `docs/screenshots/exceutive-overview.png`.

---

## License & Author

Licensed under the [MIT License](LICENSE).

**Ram Ritheesh**
- GitHub: [github.com/ramritheesh](https://github.com/ramritheesh)
- LinkedIn: [linkedin.com/in/k-v-ram-ritheesh-068122300](https://www.linkedin.com/in/k-v-ram-ritheesh-068122300/)
