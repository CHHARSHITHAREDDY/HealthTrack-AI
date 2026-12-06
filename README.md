# HealthTrack AI — Intelligent Symptom Checker

HealthTrack AI is a full-stack machine learning web application built for patients who want to better understand their symptoms before visiting a healthcare provider. Users can enter or select symptoms, receive at least three ranked potential health conditions with confidence scores and next-step guidance, receive urgent-care triage banners on emergency red-flag symptoms, and save or export their assessment results.

> **Medical Disclaimer:** HealthTrack AI is an educational prototype trained on a synthetic mock dataset. **It does NOT provide a medical diagnosis and is NOT a substitute for professional medical advice, diagnosis, or treatment.** If you are experiencing a medical emergency (such as chest pain, difficulty breathing, severe bleeding, fainting, or signs of stroke), call your local emergency services immediately.

---

## Features & Requirements Coverage

- **Symptom Input & Validation:** Supports free-text, comma/newline-separated symptoms, and quick-add common symptom tags. Submitting without symptoms displays the exact validation error: `Please enter at least one symptom` (enforced both client-side and server-side).
- **Machine Learning Prediction:** Uses a scikit-learn `TfidfVectorizer` + `LogisticRegression` pipeline trained on a deduplicated mock symptom dataset (`553` unique records across `10` primary-care conditions), with shared `clean_symptoms()` preprocessing across training and inference.
- **Emergency Red-Flag Triage:** Automatically flags emergency symptoms (such as `chest pain`, `shortness of breath`, `difficulty breathing`, `severe bleeding`, `fainting`, `face drooping`, `slurred speech`) with `"emergency": true` in the API response and a prominent **Seek urgent medical care / call emergency services** banner above the results while still returning at least 3 ranked conditions.
- **Results Display & Saving:** Renders a dedicated Results page (`/results`) showing at least the top 3 predicted conditions, visual confidence bars, urgency badges, care guidance, and options to **Save Results** (`localStorage` under **Saved Results**), **Export JSON**, or **Print**.
- **Graceful Error Handling:** If inputs contain only modifier words (e.g., `"mild"`), do not match known clinical terms (`"asdfghjkl"`), fall below the confidence threshold, or the model cannot load, the app displays: `Unable to predict conditions at this time`.

---

## Architecture & Key Decisions

```text
ml/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI app, CORS, validation handler, traversal-safe SPA serving
│   │   ├── predictor.py     # Model loader, TF-IDF signal checks, red-flag triage, ranking
│   │   └── schemas.py       # Pydantic validation & response contracts
│   ├── ml/
│   │   ├── preprocessing.py # Shared clean_symptoms() & detect_emergency_symptoms()
│   │   ├── dataset.py       # Deterministic 10-condition mock dataset & deduplication
│   │   ├── train.py         # 5-fold CV, 3-model comparison, clean & noisy test eval
│   │   ├── data/            # Generated mock_symptoms_dataset.csv
│   │   └── artifacts/       # Serialized model.joblib, metrics.json, symptom_catalog.json
│   └── tests/               # Pytest unit, ML, security & API integration tests
├── docs/
│   ├── AUDIT_REPORT.md      # Independent pre-remediation technical audit report
│   └── CODE_WALKTHROUGH.md  # Guided code walkthrough & reviewer Q&A
├── frontend/
│   ├── src/
│   │   ├── components/      # Header, SymptomInputForm, ResultsDisplay, SavedAssessments
│   │   ├── services/        # Typed API client & localStorage/JSON export helpers
│   │   └── __tests__/       # Vitest + React Testing Library UI tests
├── notebooks/
│   └── model_training.ipynb # Step-by-step ML training, CV, & noisy evaluation notebook
└── pyproject.toml           # Pytest configuration
```

### Key Technical Decisions

1. **Shared Preprocessing (`clean_symptoms`) Across Training & Inference:** Both `backend/ml/train.py` and `backend/app/predictor.py` invoke `clean_symptoms()` from `backend/ml/preprocessing.py` (splitting on commas/newlines, lowercasing, collapsing spaces, stripping standalone modifier words, and deduplicating) to eliminate training/serving skew and prevent modifier-only false positives like `"mild"`.
2. **Deduplicated Stratified Splitting:** Cleaning and deduplicating before `train_test_split(..., stratify=labels, random_state=42)` reduces `600` raw samples to `553` unique strings (`442` train / `111` test) with `0` exact string overlap between splits.
3. **TF-IDF (Unigrams + Bigrams) + Logistic Regression:** Multi-word clinical phrases (`"sore throat"`, `"painful urination"`) stay intact via `ngram_range=(1, 2)`, while `LogisticRegression` produces smooth multi-class probabilities across all 10 conditions.
4. **Dual Client + Server Validation & Guardrails:** Empty submissions are blocked in the UI and validated by Pydantic on `/api/predict`; OOV inputs (`nnz == 0`), modifier-only inputs, and low-confidence predictions (`max_proba < 0.14`) return `Unable to predict conditions at this time`.

---

## Model Training & Evaluation

### Dataset

The raw mock dataset (`backend/ml/data/mock_symptoms_dataset.csv`) is deterministically generated (`seed=42`) by `backend/ml/dataset.py` with **600 raw samples** (60 per condition) across 10 conditions:

- Common Cold, Influenza (Flu), Seasonal Allergies (Allergic Rhinitis), Migraine, Gastroenteritis, Streptococcal Pharyngitis (Strep Throat), Acute Bronchitis, Urinary Tract Infection (UTI), Tension Headache, Sinusitis

After `clean_symptoms()` normalization and `deduplicate_dataset()`, **553 unique samples** remain (`47` duplicates removed, `54–57` samples per condition, `0` exact train/test overlap).

### Cross-Validation Comparison & Test Metrics

`backend/ml/train.py` (and `notebooks/model_training.ipynb`) evaluates three classifiers on the same **5-fold Stratified Cross-Validation** (`442` training samples, `random_state=42`), then evaluates the chosen model on both the **clean held-out test set** (`111` samples) and a **noisy test set** (one random symptom dropped + one random unrelated symptom added per test sample, `seed=42`):

| Model | 5-Fold CV Accuracy | 5-Fold CV Macro F1 |
| --- | --- | --- |
| **Logistic Regression** (`C=2.5`) | **99.55%** (±0.55%) | **0.9955** (±0.0055) |
| Multinomial Naive Bayes (`alpha=0.5`) | 99.55% (±0.55%) | 0.9955 (±0.0055) |
| Random Forest (`n_estimators=200`) | 99.55% (±0.55%) | 0.9954 (±0.0056) |

**Why Logistic Regression was chosen:** All three classifiers achieve identical 5-fold CV accuracy (`99.55%`) on the clean mock vocabulary, while Logistic Regression ties for highest CV macro F1 (`0.9955`) and produces smooth, well-separated multi-class softmax probabilities with low latency and a compact serialized model (`~74 KB`).

| Evaluation Split | Accuracy | Macro F1 | Top-3 Accuracy |
| --- | --- | --- | --- |
| **Clean Held-Out Test (`111` samples)** | **99.10%** | **0.9909** | **100.00%** |
| **Noisy Held-Out Test (`111` samples, 1 dropped + 1 unrelated added)** | **87.39%** | **0.8745** | **98.20%** |

### Retraining the Model

To regenerate the mock dataset, retrain all candidates, and rewrite `backend/ml/artifacts/` (`model.joblib`, `metrics.json`, `symptom_catalog.json`):

**Windows (PowerShell):**
```powershell
backend\.venv\Scripts\python.exe -m backend.ml.train
```

**macOS / Linux:**
```bash
backend/.venv/bin/python -m backend.ml.train
```

---

## Setup & Running the Application

### Prerequisites

- **Python** 3.10+ (tested on Python 3.14.6)
- **Node.js** 18+ and **npm** (tested on Node v24.18.0)

> **Windows Note:** If `python` triggers the Microsoft Store stub (`The file cannot be accessed by the system`), use `py -3` or the full path to your Python executable when creating the virtual environment.

### 1. Backend Setup

**Windows (PowerShell):**
```powershell
python -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
backend\.venv\Scripts\python.exe -m backend.ml.train
```

**macOS / Linux:**
```bash
python3 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
backend/.venv/bin/python -m backend.ml.train
```

### 2. Frontend Setup

**Windows / macOS / Linux:**
```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. Run the Application

**Option A — Single-Server Mode (FastAPI serves API + built React app on port `8000`):**

- **Windows (PowerShell):**
  ```powershell
  backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
  ```
- **macOS / Linux:**
  ```bash
  backend/.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
  ```

Open `http://127.0.0.1:8000` in your browser.

**Option B — Development Mode (Hot Reload):**

- Terminal 1 (Backend API):
  - Windows: `backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000`
  - macOS / Linux: `backend/.venv/bin/python -m uvicorn backend.app.main:app --reload --port 8000`
- Terminal 2 (Vite Dev Server with `/api` proxy):
  ```bash
  cd frontend
  npm run dev
  ```

Open `http://localhost:5173` in your browser.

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
  "matched_terms": ["aches", "body", "body aches", "chills", "fever"],
  "emergency": false,
  "emergency_symptoms": [],
  "emergency_message": null,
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

### 2. Emergency Red-Flag Triage (`POST /api/predict`)

**Request:**
```json
{
  "symptoms": ["chest pain", "shortness of breath"],
  "top_k": 3
}
```

**Response (`200 OK`):**
```json
{
  "input_symptoms": ["chest pain", "shortness of breath"],
  "matched_terms": ["breath", "chest", "pain", "shortness", "shortness breath"],
  "emergency": true,
  "emergency_symptoms": ["chest pain", "shortness of breath"],
  "emergency_message": "Seek urgent medical care / call emergency services immediately if you are experiencing these warning symptoms.",
  "model_name": "logistic_regression",
  "predictions": [
    {
      "condition": "Acute Bronchitis",
      "confidence": 0.6233,
      "confidence_percent": 62.3,
      "urgency": "Moderate"
    },
    {
      "condition": "Urinary Tract Infection (UTI)",
      "confidence": 0.0639,
      "confidence_percent": 6.4,
      "urgency": "Moderate"
    },
    {
      "condition": "Sinusitis",
      "confidence": 0.0554,
      "confidence_percent": 5.5,
      "urgency": "Low"
    }
  ]
}
```
*(The frontend renders a high-contrast **"Seek urgent medical care / call emergency services"** alert banner above the 3 predicted conditions.)*

### 3. Empty Symptom Submission

**Request:** `{"symptoms": []}`  
**Response (`422`):** `{"detail": "Please enter at least one symptom"}`

### 4. Unrecognized or Modifier-Only Input

**Request:** `{"symptoms": ["asdfghjkl"]}` or `{"symptoms": ["mild"]}`  
**Response (`422`):** `{"detail": "Unable to predict conditions at this time"}`

---

## Running Tests

**Backend Tests (`24` tests covering preprocessing, ML pipeline, triage, path-traversal guard & API):**
- Windows: `backend\.venv\Scripts\python.exe -m pytest -v`
- macOS / Linux: `backend/.venv/bin/python -m pytest -v`

**Frontend Tests (`4` tests covering validation, results view, saving, emergency banner & error handling):**
```bash
cd frontend
npm test
```

---

## Limitations

- **Synthetic Mock Data:** All `600` raw samples (`553` deduplicated) are generated from rule-based symptom profiles across `10` conditions (`backend/ml/dataset.py`). Near-perfect clean accuracy (`99.10%`) reflects the separability of the synthetic templates and is **not** representative of real-world clinical accuracy (as demonstrated by the noisy stress-test dropping Top-1 accuracy to `87.39%`).
- **Uncalibrated Probabilities:** Confidence percentages come directly from `LogisticRegression.predict_proba` across 10 mock classes and do not represent real-world disease prevalence.
- **Limited Clinical Scope:** Only 10 common primary-care conditions are modeled, and free-text typos outside the TF-IDF vocabulary are rejected with `Unable to predict conditions at this time`.
- **Not a Medical Device:** Predictions are strictly informational pre-visit suggestions and must never replace clinical evaluation.

---

## AI Usage

- **AI Tool Used:** Google Antigravity was used for project scaffolding and generating the backend (`backend/app/`, `backend/ml/`), React frontend (`frontend/src/`), automated test suites (`backend/tests/`, `frontend/src/__tests__/`), training notebook (`notebooks/model_training.ipynb`), and documentation (`README.md`, `docs/CODE_WALKTHROUGH.md`).
- **What Was Verified and Changed Afterwards:**
  - Verified Python 3.14 dependency installation, ran `backend.ml.train`, executed all `24` backend `pytest` tests and `4` frontend `vitest` tests, built the production frontend (`vite build`), and tested end-to-end live `uvicorn` HTTP endpoints.
  - Resolved a `tsc -b` TypeScript build error by adding `"vite/client"` in `frontend/tsconfig.json`, and resolved an accessible button-name collision in `ResultsDisplay.tsx` for Vitest.
  - **Audit Findings & Remediations:** An independent audit (`docs/AUDIT_REPORT.md`) uncovered (1) `12.5%` train/test string leakage in the mock split, (2) missing emergency red-flag triage for inputs like `"chest pain, shortness of breath"`, (3) a modifier-word bug where `"mild"` falsely predicted `Common Cold` (`40.1%`), (4) a skipped training test when `model.joblib` existed on disk, and (5) a missing `.resolve().is_relative_to(...)` path-traversal guard in `serve_spa`. All five issues were fixed, covered by new tests, and re-verified across clean and noisy evaluation splits.
