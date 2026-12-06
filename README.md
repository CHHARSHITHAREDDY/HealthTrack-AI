# HealthTrack AI — Intelligent Symptom Checker

HealthTrack AI is a full-stack machine learning web application built for patients who want to better understand their symptoms before visiting a healthcare provider. Users can enter or select symptoms, receive at least three ranked potential health conditions with calibrated confidence scores and next-step guidance, and save or export their assessment results.

> **Medical Disclaimer:** HealthTrack AI is an educational prototype trained on a synthetic mock dataset. It does not provide medical diagnoses. Always consult a qualified healthcare professional for medical advice, diagnosis, or treatment.

---

## Features & Requirements Coverage

- **Symptom Input & Validation:** Supports free-text, comma-separated symptoms, and quick-add common symptom tags. Submitting without any symptoms displays the validation error: `Please enter at least one symptom`.
- **Machine Learning Prediction:** Uses a scikit-learn `TfidfVectorizer` + `LogisticRegression` pipeline trained on a balanced 600-record mock symptom dataset across 10 common primary-care conditions.
- **Results Display & Saving:** Renders a dedicated Results page (`/results`) showing at least the top 3 predicted conditions, visual confidence bars, urgency badges, care guidance, and options to **Save Results** (persisted in `localStorage` under **Saved Results**), **Export JSON**, or **Print**.
- **Graceful Error Handling:** If symptoms do not match known clinical terms, fall below the confidence threshold, or the model is unavailable, the app gracefully displays: `Unable to predict conditions at this time`.

---

## Architecture & Key Decisions

```text
ml/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI app, CORS, validation handler, SPA static serving
│   │   ├── predictor.py     # Model loader, TF-IDF signal checks, confidence ranking
│   │   └── schemas.py       # Pydantic validation & response contracts
│   ├── ml/
│   │   ├── dataset.py       # Deterministic 10-condition mock dataset & deduplication
│   │   ├── preprocessing.py # Shared clean_symptoms() used by training & inference
│   │   ├── train.py         # 5-fold CV, 3-model comparison, artifact & metrics export
│   │   ├── data/            # Generated mock_symptoms_dataset.csv
│   │   └── artifacts/       # Serialized model.joblib, metrics.json, symptom_catalog.json
│   └── tests/               # Pytest unit & API integration tests
├── notebooks/
│   └── model_training.ipynb # Step-by-step ML training & evaluation walkthrough
├── frontend/
│   ├── src/
│   │   ├── components/      # Header, SymptomInputForm, ResultsDisplay, SavedAssessments
│   │   ├── services/        # Typed API client & localStorage/JSON export helpers
│   │   └── __tests__/       # Vitest + React Testing Library UI tests
└── pyproject.toml           # Pytest configuration
```

### Key Technical Decisions

1. **FastAPI + scikit-learn Backend & React + TypeScript Frontend:** Separating the ML inference API from the React SPA keeps model training, validation, and UI presentation cleanly decoupled while allowing FastAPI to serve the compiled `frontend/dist` bundle in production from a single server process.
2. **TF-IDF (Unigrams + Bigrams) + Logistic Regression (with Shared Preprocessing):** Both training and live prediction call the same `clean_symptoms()` function (`backend/ml/preprocessing.py`) to prevent training/serving skew (lowercasing, whitespace collapsing, comma/newline splitting, standalone modifier removal, and deduplication). Multi-word symptom phrases like `"sore throat"` and `"painful urination"` are preserved via `ngram_range=(1, 2)` while `LogisticRegression` outputs smooth softmax probabilities across all 10 conditions.
3. **Out-of-Vocabulary & Confidence Guardrails:** Rather than forcing an arbitrary prediction on gibberish (e.g., `"asdfghjkl"`), `SymptomPredictor` checks both `tfidf.transform(...).nnz > 0` and a minimum top-class probability threshold (`0.14` vs. `0.10` uniform baseline), returning `Unable to predict conditions at this time` when no meaningful signal exists.
4. **Dual Client + Server Validation:** Empty symptom submissions are caught immediately in the browser and also enforced on the backend via Pydantic field validators (`Please enter at least one symptom`).

---

## Model Training & Evaluation

### Dataset

The raw mock dataset (`backend/ml/data/mock_symptoms_dataset.csv`) is deterministically generated (`seed=42`) by `backend/ml/dataset.py` with **600 raw samples** (60 per condition) across 10 conditions. After shared `clean_symptoms()` normalization and deduplication via `deduplicate_dataset()`, **553 unique samples** remain (`47` duplicates removed, `54–57` samples per class, `0` exact train/test overlap):

- Common Cold
- Influenza (Flu)
- Seasonal Allergies (Allergic Rhinitis)
- Migraine
- Gastroenteritis
- Streptococcal Pharyngitis (Strep Throat)
- Acute Bronchitis
- Urinary Tract Infection (UTI)
- Tension Headache
- Sinusitis

### Training & Metrics

`backend/ml/train.py` (and the interactive walkthrough in `notebooks/model_training.ipynb`) performs an 80/20 stratified train/test split (`442` train / `111` test, `random_state=42`), compares three candidate models via **5-fold Stratified Cross-Validation**, evaluates held-out test metrics including **Top-3 accuracy**, and exports `model.joblib`, `metrics.json`, and `symptom_catalog.json`:

| Model | 5-Fold CV Accuracy | 5-Fold CV Macro F1 | Held-Out Test Accuracy | Test Macro F1 | Top-3 Accuracy |
| --- | --- | --- | --- | --- | --- |
| **Logistic Regression** (`C=2.5`) | **99.55%** (±0.55%) | **0.9955** (±0.0055) | **99.10%** | **0.9909** | **100.00%** |
| Multinomial Naive Bayes (`alpha=0.5`) | 99.55% (±0.55%) | 0.9955 (±0.0055) | — | — | — |
| Random Forest (`n_estimators=200`) | 99.55% (±0.55%) | 0.9954 (±0.0056) | — | — | — |

**Why Logistic Regression was chosen:** All three candidates match on 5-fold CV accuracy (`99.55%`), while Logistic Regression ties for highest CV macro F1 (`0.9955`) and produces smooth, well-separated multi-class softmax probabilities with low inference latency and a compact serialized artifact. On the held-out 111-sample test set, 110/111 predictions are exact (1 Seasonal Allergies sample predicted as Common Cold, with `100.00%` Top-3 accuracy).

> **Note on Metrics:** Even after exact-string deduplication, the mock dataset is generated from structured symptom profiles, so synthetic performance remains much higher than real-world clinical text. Real-world deployment would require validated medical corpora, clinical review, and probability calibration.

To retrain the model and regenerate evaluation artifacts:

```powershell
backend\.venv\Scripts\python.exe -m backend.ml.train
```

---

## Setup & Running the Application

### Prerequisites

- **Python** 3.10+ (tested on Python 3.14.6)
- **Node.js** 18+ and **npm** (tested on Node v24.18.0)

### 1. Backend Setup

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
backend\.venv\Scripts\python.exe -m backend.ml.train
```

### 2. Frontend Setup

```powershell
cd frontend
npm install
npm run build
cd ..
```

### 3. Run the Application

**Option A — Single-Server Mode (FastAPI serves API + built React app):**

```powershell
backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

**Option B — Development Mode (Hot Reload):**

Terminal 1 (Backend API):
```powershell
backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000
```

Terminal 2 (Vite Dev Server with `/api` proxy):
```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## How to Use the App

1. Open the Symptom Checker home page.
2. Type symptoms (e.g., `fever, chills, body aches`) into the input field or click quick-add symptom chips.
3. Click **Analyze Symptoms**.
4. Review the **Potential Health Conditions** results page showing at least 3 ranked conditions, confidence scores, urgency levels, and care guidance.
5. Click **Save Results** to store the report in **Saved Results**, **Export JSON** to download a copy, or **Print** for your appointment.

---

## Example Inputs & Outputs

### 1. Valid Symptom Prediction (`POST /api/predict`)

**Request:**
```json
{
  "symptoms": ["fever", "chills", "body aches"],
  "top_k": 3
}
```

**Response (`200 OK`):**
```json
{
  "input_symptoms": ["fever", "chills", "body aches"],
  "matched_terms": ["aches", "body", "body aches", "chills", "chills body", "fever", "fever chills"],
  "model_name": "logistic_regression",
  "predictions": [
    {
      "condition": "Influenza (Flu)",
      "confidence": 0.9577,
      "confidence_percent": 95.8,
      "urgency": "Moderate",
      "description": "An acute viral respiratory illness characterized by sudden systemic symptoms.",
      "guidance": "Rest, drink plenty of fluids, and consult a clinician early if high risk or worsening."
    },
    {
      "condition": "Acute Bronchitis",
      "confidence": 0.0057,
      "confidence_percent": 0.6,
      "urgency": "Moderate"
    },
    {
      "condition": "Gastroenteritis",
      "confidence": 0.0052,
      "confidence_percent": 0.5,
      "urgency": "Moderate"
    }
  ]
}
```

### 2. Empty Symptom Submission

**Request:** `{"symptoms": []}`  
**Response (`422`):** `{"detail": "Please enter at least one symptom"}`

### 3. Unrecognized / Unpredictable Input

**Request:** `{"symptoms": ["asdfghjkl"]}`  
**Response (`422`):** `{"detail": "Unable to predict conditions at this time"}`

---

## Running Tests

### Backend Tests (21 tests covering preprocessing, ML pipeline, validation, & API)

```powershell
backend\.venv\Scripts\python.exe -m pytest -v
```

### Frontend Tests (3 tests covering validation, results view & saving, & error handling)

```powershell
cd frontend
npm test
```

---

## AI Usage Disclosure

In accordance with the project AI policy, here is a transparent breakdown of AI tool usage:

- **AI Tools Used:** Google Antigravity powered by Gemini 4 Hydrogen.
- **Parts Touched:** Initial repository structure, mock dataset generation (`backend/ml/dataset.py`), scikit-learn training and evaluation script (`backend/ml/train.py`), FastAPI endpoints and schemas (`backend/app/`), React + TypeScript UI components and styles (`frontend/src/`), automated pytest/Vitest test suites, and this `README.md`.
- **What Was Verified & Changed Afterwards:**
  - Verified Python 3.14 wheel installation and ran `backend.ml.train` directly to confirm 5-fold cross-validation and held-out test metrics (`metrics.json`).
  - Diagnosed and resolved a `tsc -b` TypeScript compilation error by adding `"vite/client"` to `frontend/tsconfig.json` for `import.meta.env` support.
  - Updated the post-save button label in `ResultsDisplay.tsx` (`"Saved to Assessments"`) to eliminate an accessible-role collision with the header navigation button during React Testing Library checks.
  - Executed all 17 backend `pytest` tests, all 3 frontend `vitest` tests, `vite build`, and live `uvicorn` HTTP probes across valid, empty, and unrecognized inputs.
