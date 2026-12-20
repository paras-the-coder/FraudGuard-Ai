# FraudGuard AI — Insurance Claim Fraud Detection System

[![Python](https://img.shields.io/badge/Python-3.13-blue?style=flat-square&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-19-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)

FraudGuard AI is a Machine Learning-powered insurance claim fraud detection system designed to identify suspicious automobile insurance claims and support fraud investigation workflows.

The project combines:

* Machine Learning
* Business-rule intelligence
* A FastAPI scoring backend
* A React web interface for single-claim and batch screening
* Risk scoring, SHAP explanations, and downloadable reports

---

# Application Preview

<img width="1505" height="902" alt="image" src="https://github.com/user-attachments/assets/8a9f8957-f370-48b4-8ce9-51899285db89" />


---

# Problem Statement

Insurance fraud causes significant financial losses for insurance companies every year. Fraudulent claims may include:

* fake accidents
* exaggerated injury claims
* inflated repair costs
* staged collisions
* false theft reports

Manually reviewing every claim is expensive and time-consuming.

FraudGuard AI helps identify high-risk claims early, prioritize investigations, and improve fraud screening efficiency.

---

# Insurance Domain

This project focuses on:

```text
Automobile Insurance Claim Fraud Detection
```

The dataset contains automobile accident and insurance claim records including:

* customer information
* policy details
* accident details
* claim financials
* vehicle information
* fraud labels

Target Variable:

```text
Fraudulent Claim vs Legitimate Claim
```

---

# Features Used

### Model Input Features

The model pipeline (`MODEL_INPUT_COLUMNS` in `src/config.py`) uses these columns:

**Numeric**

* months_as_customer
* age
* policy_deductable
* policy_annual_premium
* incident_hour_of_the_day
* number_of_vehicles_involved
* bodily_injuries
* witnesses
* auto_year
* total_claim_amount
* claim_ratio
* incident_year
* vehicle_age
* csl_per_person
* csl_per_accident
* days_between_policy_incident

**Categorical**

* policy_state
* insured_sex
* insured_education_level
* insured_occupation
* insured_relationship
* incident_type
* collision_type
* incident_severity
* authorities_contacted
* incident_state
* incident_city
* property_damage
* police_report_available

**Dates**

* policy_bind_date
* incident_date

### Extra Claim Inputs (Validation and Business Rules)

The API request (`ClaimRequest` in `api/schemas.py`) also accepts these fields. They are not direct model inputs; they are used for input validation and business-rule signals:

* policy_csl (split into `csl_per_person` and `csl_per_accident`)
* injury_claim
* property_claim
* vehicle_claim

---

# Feature Engineering

These features are created in `src/data.py` before the model runs:

* claim_ratio — total_claim_amount / policy_annual_premium
* incident_year — year of incident_date
* vehicle_age — incident_year - auto_year
* days_between_policy_incident — incident_date - policy_bind_date
* csl_per_person and csl_per_accident — parsed from policy_csl

These engineered features help capture suspicious claim behavior and fraud-related patterns.

---

# Model Performance

The final model selected for this project is **XGBoost (Balanced)**.

After dropping noisy features like `insured_hobbies`, multiple algorithms were evaluated in the notebooks. **XGBoost (Balanced)** was chosen as the primary production model due to its high overall accuracy, balanced F2 score, and superior handling of non-linear feature interactions.

| Model | Accuracy | Recall | F1 Score | F2 Score | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| **XGBoost (Balanced)** ✓ | **0.830** | 0.735 | **0.679** | **0.711** | 0.778 |
| Logistic Regression | 0.740 | **0.755** | 0.587 | 0.678 | **0.796** |

## Why XGBoost Was Selected

In insurance fraud detection, catching suspicious claims requires balancing accuracy, fraud recall, and feature interaction modeling. **XGBoost (Balanced)** was selected because:

- **Higher Overall Accuracy & F1/F2 Balance:** Achieves 83.0% accuracy and a 0.711 F2 score, outperforming Logistic Regression's overall accuracy and F1 score.
- **Handles Non-Linear Feature Interactions:** Captures complex multi-variable risk signals (such as Major Damage combined with high claim ratios or short tenure) that simple linear models miss.
- **Tree-Based SHAP Explainability:** Pairs directly with `shap.TreeExplainer` to provide exact instance-level feature attributions without linear model assumptions.

The final model is not intended to automatically reject claims. Instead, it acts as a **fraud risk screening tool** that helps prioritize claims for manual or SIU review.

### Model Performance Visuals

<img width="1782" height="884" alt="model_comparison" src="https://github.com/user-attachments/assets/e2466747-82d3-4cd2-939b-0123c4bf7380" />

---

## Explainability & Risk Interpretation

FraudGuard AI uses **SHAP (SHapley Additive exPlanations)** via `shap.TreeExplainer`
to generate per-prediction, instance-level explanations for the XGBoost model.

Each prediction shows which features pushed the fraud probability up or down
for that specific claim — providing claim-specific reasoning.

SHAP analysis revealed that `incident_severity == "Major Damage"` (60.5% fraud rate) dominates the base model on this 1,000-row dataset. Dropping non-causal features like `insured_hobbies` removed spurious correlations, and layering business rules + SHAP on top prevents the system from relying solely on severity alone.

### Fraud Rate by Incident Severity

| Incident Severity | Total Claims | Fraud Claims | Fraud Rate (%) |
|---|:---:|:---:|:---:|
| **Major Damage** | 276 | 167 | **60.5%** |
| **Total Loss** | 280 | 36 | 12.9% |
| **Minor Damage** | 354 | 38 | **10.7%** |
| **Trivial Damage** | 90 | 6 | 6.7% |

> **Why Business Rules + SHAP Are Layered On Top:** Because `incident_severity == "Major Damage"` (60.5% fraud rate) dominates the base XGBoost model on this 1,000-row dataset, post-model business rules and per-prediction SHAP attributions are layered on top to surface multi-signal fraud indicators and provide transparent reasoning.

Explanations support fraud-risk interpretation workflows but should not be treated
as legal or causal proof of fraud.

---

# Hybrid Fraud Detection Logic

FraudGuard AI outputs `fraud_probability` as a **hybrid risk score** combining:

1. Base ML probability (`base_fraud_probability` from the XGBoost pipeline)
2. Post-model business-rule adjustment (`rule_signals`)

Scoring & triage thresholds:

* **`0.50` binary cutoff**: classifies `prediction` as `Fraud` (`>= 0.50`) vs `Legitimate` (`< 0.50`)
* **`0.35` / `0.65` triage bands**: assigns `risk_level` as **Low** (`< 0.35`), **Medium** (`0.35–0.65`), or **High** (`>= 0.65`)
* The hybrid probability is clipped to a maximum of `0.95`

Business-rule adjustments (`src/rules.py`):

| Rule | Adjustment |
| --- | --- |
| Minor Damage severity with injury claim >= 10,000 and injury-to-damage ratio >= 1.5 | +0.18 |
| Missing/unknown police report, 0 witnesses, and injury claim >= 10,000 | +0.12 |
| Customer tenure <= 12 months and total claim >= 50,000 | +0.10 |
| Injury claim >= 65% of total claim and total claim >= 25,000 | +0.08 |

The API also validates each claim before scoring: claim components must add up to `total_claim_amount` within 100, dates must be valid, the vehicle year cannot be after the incident year, and the policy bind date cannot be after the incident date. Invalid claims return HTTP 422.

---

# Application Features

The web interface (`web/`) is a React + TypeScript + Vite app with three pages:

* **Overview** — explains the workflow and links to the claim form (the header shows backend API status on every page)
* **Score a claim** — single-claim form with validation, hybrid risk score, rule signals, SHAP top risk drivers, and HTML/PDF report downloads
* **Batch** — upload a CSV of claims, validate each row in the browser, score them through the API, and download the results as CSV

Backend API endpoints (`api/main.py`):

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Check API status, model loaded flag, and model type |
| POST | `/predict` | Score one claim; optional SHAP explanation (`include_explanation`, `explanation_limit`) |
| POST | `/predict/batch` | Score 1 to 500 claims per call and return risk-level counts |
| POST | `/report` | Build an HTML or PDF investigation report for one claim (`format=html\|pdf`) |

The frontend splits batch uploads into chunks of 500 claims per request. The allowed browser origins can be set with the `FRAUDGUARD_ALLOWED_ORIGINS` environment variable (comma separated, default `*`).

### Prediction Demo

<img width="1647" height="888" alt="image" src="https://github.com/user-attachments/assets/6116c03e-cb5e-47f1-89d6-b48f31f98c3d" />

<img width="1655" height="895" alt="image" src="https://github.com/user-attachments/assets/f640ed6d-c81a-4edc-adc1-d0748981a231" />



---

# Tech Stack

- **Programming & Data Processing**: Python 3.13, Pandas, NumPy
- **Machine Learning**: Scikit-learn, Imbalanced-learn / SMOTE, Logistic Regression, Random Forest, XGBoost, Joblib for model serialization
- **Data Visualization**: Plotly, Matplotlib, Seaborn
- **Backend API**: FastAPI, Pydantic, Uvicorn
- **Frontend**: React 19, TypeScript, Vite, Tailwind CSS v4, React Router
- **Model Explainability & Reporting**: SHAP (TreeExplainer), per-prediction feature contributions, business-rule fraud signals, HTML and PDF investigation report generation
- **Testing**: pytest, FastAPI TestClient (dev dependency `httpx`)

---

# Run Locally

### Backend

```bash
uv sync
uv run uvicorn api.main:app --port 8000
```

The API starts at `http://127.0.0.1:8000`. Interactive docs are at `http://127.0.0.1:8000/docs`.

### Frontend

```bash
cd web
npm install
npm run dev
```

The UI starts at `http://127.0.0.1:5173`. It calls `http://127.0.0.1:8000` by default. Set `VITE_API_URL` to use a different API address.

### Tests

```bash
uv run pytest
```

There is no hosted live demo link in this repository yet.

---

# 📁 Project Structure

```text
FraudGuard-AI/
│
├── api/                  FastAPI backend (main.py, schemas.py)
├── src/                  Shared data, model, rules, explainability, and report code
├── web/                  React + TypeScript + Vite frontend
│   └── src/
│       ├── pages/        Home, Predict, Batch pages
│       ├── components/   Shared UI components
│       └── lib/          API client and CSV batch helpers
├── models/               Trained model artifact (best_model.pkl)
├── data/                 Insurance claims dataset
├── notebooks/            EDA and model training notebooks
├── plots/                Saved model evaluation plots
├── tests/                pytest suite for API and model pipeline
├── pyproject.toml        Python dependencies (uv)
├── requirements.txt      pip requirements
└── README.md
```

---

# System Flow

```text
Raw Insurance Claim
        │
        ▼
Input Validation (dates, claim totals, vehicle year)
        │
        ▼
Feature Engineering
(claim_ratio, vehicle_age, days_between_policy_incident, csl splits)
        │
        ▼
Balanced XGBoost Pipeline
(StandardScaler + OneHotEncoder + scale_pos_weight + XGBoost)
        │
        ▼
Base ML Probability (`base_fraud_probability`)
        │
        ▼
Business Rule Adjustment
(injury-to-damage ratio, missing police report, short tenure, claim dominance)
        │
        ▼
Hybrid Risk Score (`fraud_probability`) + Signals
        │
        ├── Binary cutoff: `0.50` (`Fraud` >= 0.50, `Legitimate` < 0.50)
        └── Triage bands:
            ├── Low    (< 0.35)       → Auto-approve
            ├── Medium (0.35 – 0.65)  → Manual review
            └── High   (>= 0.65)      → Escalate to SIU
```

---

# Limitations

FraudGuard AI is a fraud-screening support tool, not a final fraud decision system.

- The predictions are based on probabilities, so the model may sometimes predict fraud incorrectly or miss some fraud cases.
- The dataset is small in size (1,000 rows). Real-world insurance fraud systems require significantly larger and more diverse datasets.
- Human investigation is still required for final fraud decisions.
- The deployed model prioritizes explainability and recall over maximum predictive performance.
- Some business-rule checks in the API are manually designed and may not fully represent real insurance company workflows.
- Model performance is based on historical labeled data and may not perform well on completely new or evolving fraud patterns.
- Some input fields are simplified or internally generated for demo purposes.
- The model can produce false positives and false negatives.
- Feature contribution explanations only show which factors influenced the prediction. They should not be treated as legal proof of fraud.
- The app does not include production monitoring, drift detection, or real-time claim system integration.

FraudGuard AI should be viewed as a fraud risk assessment and investigation support tool rather than a fully automated fraud detection system.

---

# Future Improvements

- Deploy the FastAPI backend and React UI to a hosting platform
- Ensemble learning models (stacking LR + XGBoost)
- Real-time API integration with claims management systems
- User authentication and role-based access
- Claim history tracking and trend analysis
- Production-grade monitoring and model drift detection
- Larger, more diverse training dataset to reduce spurious correlations

---

# What I Learned

* Built an end-to-end ML pipeline using XGBoost with `scale_pos_weight` class balancing inside a scikit-learn `Pipeline` to prevent data leakage
* Used `make_scorer(fbeta_score, beta=2)` with `RandomizedSearchCV` so hyperparameter tuning optimized directly for fraud recall and F2 score
* Integrated SHAP (`shap.Explainer` in the notebook, `shap.TreeExplainer` in the app) to generate instance-level feature attributions for non-linear tree models
* Designed business-rule post-processing on top of model probability scores to capture domain fraud signals that statistical features alone cannot express
* Identified and removed spurious feature correlations (`insured_hobbies`) to ensure model explainability relies purely on genuine risk factors
* Served the model through a FastAPI backend and built a separate React frontend that consumes the API

---

# Conclusion

FraudGuard AI demonstrates how Machine Learning and business-rule intelligence can work together to support insurance fraud investigation workflows.

The project focuses not only on prediction accuracy, but also on:

* explainability
* fraud reasoning
* business value
* investigation support

making it closer to a realistic fraud analytics application rather than a simple ML notebook project.
