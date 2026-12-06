# HealthTrack AI — Code Walkthrough & Reviewer Guide

This guide walks through the codebase in execution order—from shared preprocessing and model training to FastAPI serving and the React frontend—followed by a complete request trace and answers to 10 common technical review questions.

---

## 1. File-by-File Reading Order

### 1. `backend/ml/preprocessing.py`
- **Purpose:** Single source of truth for symptom text normalization and emergency red-flag detection, used identically during offline training (`train.py`) and online inference (`predictor.py`) so there is no training/serving skew.
- **Key Constants & Functions:**
  - `MODIFIER_WORDS`: Frozen set of 20 standalone intensity/filler tokens (`"mild"`, `"severe"`, `"high"`, `"low"`, etc.) that are stripped so modifier-only inputs cannot trigger false-positive predictions.
  - `clean_symptoms(raw)`: Splits on commas, semicolons, and newlines; lowercases, trims, and collapses repeated whitespace; drops modifier tokens and empty strings; deduplicates while preserving order.
  - `clean_symptom_text(raw)`: Joins `clean_symptoms(raw)` with `", "` into a single canonical string for TF-IDF.
  - `EMERGENCY_SYMPTOM_PHRASES` & `detect_emergency_symptoms(raw)`: Scans both pre-cleaned and cleaned symptom phrases using word-boundary regexes for red-flag symptoms (e.g., `"chest pain"`, `"shortness of breath"`, `"difficulty breathing"`, `"severe bleeding"`, `"fainting"`, `"face drooping"`, `"slurred speech"`).

### 2. `backend/ml/dataset.py`
- **Purpose:** Defines the 10-condition synthetic clinical knowledge base, generates/loads `mock_symptoms_dataset.csv`, and deduplicates cleaned training records.
- **Key Symbols & Functions:**
  - `ConditionProfile` & `CONDITION_PROFILES`: 10 primary-care condition profiles with descriptions, guidance, urgency, `core_symptoms`, `secondary_symptoms`, and `phrase_templates`.
  - `CONDITION_METADATA`: Lookup dictionary keyed by condition name for enriching model outputs at inference time.
  - `get_symptom_catalog()`: Returns sorted unique canonical symptoms for frontend quick-add suggestions.
  - `generate_mock_dataset(samples_per_condition=60, seed=42, save_csv=True)`: Deterministically generates 600 labeled samples and writes `backend/ml/data/mock_symptoms_dataset.csv`.
  - `load_or_create_dataset(...)`: Loads the CSV if present, or generates and saves it.
  - `deduplicate_dataset(texts, labels)`: Applies `clean_symptom_text()` to every row and drops duplicates so identical feature strings cannot appear in both training and test splits.

### 3. `backend/ml/train.py`
- **Purpose:** Reproducible one-command training, cross-validation comparison, clean & noisy test evaluation, and artifact export (`python -m backend.ml.train`).
- **Key Functions:**
  - `build_pipeline(classifier)`: Builds `Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)), ("clf", classifier)])`.
  - `perturb_test_inputs(texts, labels, seed=42)`: Drops one random symptom and adds one random unrelated symptom per held-out test sample to stress-test robustness.
  - `train_and_evaluate(...)`: Deduplicates data (`600` -> `553`), creates an 80/20 stratified split (`442`/`111`), runs 5-fold `StratifiedKFold` CV (`accuracy` & `f1_macro`) across `LogisticRegression`, `MultinomialNB`, and `RandomForestClassifier`, evaluates clean and noisy test metrics (`accuracy`, `macro_f1`, `top_3_accuracy`, `confusion_matrix`), refits the chosen `LogisticRegression` pipeline on all `553` deduplicated rows, and saves `model.joblib`, `metrics.json`, and `symptom_catalog.json`.

### 4. `backend/app/predictor.py`
- **Purpose:** Runtime ML inference wrapper loaded once at FastAPI startup, enforcing OOV/confidence guardrails and red-flag triage.
- **Key Classes & Methods:**
  - `PredictionUnavailableError`: Domain exception carrying `"Unable to predict conditions at this time"`.
  - `SymptomPredictor.load()`: Deserializes `model.joblib` via `joblib.load()` and loads `metrics.json` metadata.
  - `SymptomPredictor.get_catalog()`: Returns `symptoms`, `conditions`, and model summary metrics for `GET /api/symptoms`.
  - `SymptomPredictor.predict(symptoms, top_k=3)`: Cleans inputs via `clean_symptoms()`, rejects empty/non-alphabetic/OOV (`features.nnz == 0`) or low-confidence (`max_prob < 0.14`) queries, detects red-flag warnings via `detect_emergency_symptoms()`, and returns `PredictResponse` with `>= 3` sorted `ConditionPrediction` items.

### 5. `backend/app/schemas.py`
- **Purpose:** Pydantic request/response contracts and server-side input validation.
- **Key Symbols:**
  - `EMPTY_SYMPTOM_ERROR` (`"Please enter at least one symptom"`) and `PREDICTION_UNAVAILABLE_ERROR` (`"Unable to predict conditions at this time"`).
  - `normalize_symptom_list(raw)`: Splits string/list input on `[,;\n]+`, collapses spaces, and deduplicates case-insensitively without stripping modifier words (so modifier-only inputs reach `predictor.py` and fail with `Unable to predict...` rather than `Please enter at least one symptom`).
  - `PredictRequest`: Validates non-empty symptoms, `3 <= top_k <= 10`, `<= 25` symptoms, and `<= 1000` total characters.
  - `ConditionPrediction`, `PredictResponse` (includes `emergency`, `emergency_symptoms`, `emergency_message`), and `ErrorResponse`.

### 6. `backend/app/main.py`
- **Purpose:** FastAPI application factory, lifecycle management, CORS, centralized error handlers, API routes, and traversal-safe SPA static serving.
- **Key Components:**
  - `create_app(predictor=None)`: Initializes `SymptomPredictor` in `lifespan`, configures `CORSMiddleware` for localhost origins, and attaches a `RequestValidationError` handler returning HTTP `422` `{"detail": ...}`.
  - Routes: `GET /api/health`, `GET /api/symptoms`, `POST /api/predict`.
  - `serve_spa(full_path)`: Mounts `/assets` and serves `frontend/dist` files with explicit `(dist_root / full_path).resolve().is_relative_to(dist_root)` path-traversal protection (`404` on escape attempts).

### 7. Frontend (`frontend/src/`)
- `types/health.ts`: TypeScript interfaces (`ConditionPrediction`, `PredictResponse`, `SymptomCatalogResponse`, `SavedAssessment`).
- `services/api.ts`: `fetchSymptomCatalog()` and `predictConditions()` wrapping `fetch`, parsing JSON `detail` errors, and normalizing network failures to `PREDICTION_UNAVAILABLE_ERROR`.
- `services/storage.ts`: `loadSavedAssessments()`, `saveAssessment()` (persisted in `localStorage` under `healthtrack_saved_assessments_v1`, max 20 entries), `deleteSavedAssessment()`, and `exportAssessmentAsJson()` (downloads a `.json` file).
- `App.tsx`: Top-level state (`view`: `"form" | "results" | "saved"`), `/api/symptoms` prefetch, browser `popstate` history sync, and view routing.
- `components/Header.tsx`: Sticky header with brand logo and **Symptom Checker** / **Saved Results** navigation pills + saved-count badge.
- `components/SymptomInputForm.tsx`: Symptom input box, `Enter`/`Add` chip builder, dynamic quick-add catalog suggestions, `Top 3` / `Top 5` selector, client-side empty validation (`Please enter at least one symptom`), and `role="alert"` error banner.
- `components/ResultsDisplay.tsx`: Renders the urgent-care banner (`Seek urgent medical care / call emergency services`) if `result.emergency` is true, assessment summary, ranked condition cards with animated confidence bars, **Save Results**, **Export JSON**, **Print**, and medical disclaimer.
- `components/SavedAssessments.tsx`: Displays saved browser reports with **View Report**, **Export JSON**, and **Delete** actions.

---

## 2. End-to-End Request Trace: `"fever, cough"`

1. **User Input (`SymptomInputForm.tsx`):** User types `"fever, cough"` and clicks **Analyze Symptoms**. `handleFormSubmit()` splits on `,` into `["fever", "cough"]`, sees `combined.length > 0`, and calls `onSubmit(["fever", "cough"], 3)`.
2. **HTTP Request (`services/api.ts`):** `predictConditions(["fever", "cough"], 3)` sends `POST /api/predict` with `{"symptoms": ["fever", "cough"], "top_k": 3}`.
3. **Request Validation (`main.py` -> `schemas.py`):** `PredictRequest.validate_symptoms` normalizes `["fever", "cough"]` (non-empty, `<= 25` items, `<= 1000` chars) and checks `top_k == 3` (`3 <= top_k <= 10`).
4. **Shared Cleaning & Triage (`predictor.py` -> `preprocessing.py`):**
   - `clean_symptoms(["fever", "cough"])` returns `["fever", "cough"]` -> `joined_text = "fever, cough"`.
   - `re.search(r"[a-zA-Z]{2,}", joined_text)` passes.
5. **Vectorization & Inference (`predictor.py`):**
   - `tfidf.transform(["fever, cough"])` yields `nnz > 0` with matched n-grams `["cough", "fever"]`.
   - `pipeline.predict_proba(["fever, cough"])[0]` produces probabilities across all 10 classes.
   - `max(probabilities) >= 0.14`, so top 3 indices are selected in descending probability order (`Acute Bronchitis`, `Influenza (Flu)`, `Common Cold`—or exact live order from `model.joblib`) and enriched from `CONDITION_METADATA`.
   - `detect_emergency_symptoms(["fever", "cough"])` returns `[]` -> `emergency = False`.
6. **JSON Response -> UI Rendering (`App.tsx` -> `ResultsDisplay.tsx`):** `App.tsx` sets `currentResult`, updates URL to `/results`, and `ResultsDisplay` renders the 3 condition cards with percentages, confidence bars, care guidance, **Save Results**, **Export JSON**, and medical disclaimer.

---

## 3. Ten Likely Reviewer Questions & Accurate Answers

1. **Why do all three models (`LogisticRegression`, `MultinomialNB`, `RandomForest`) score the same (`99.55%` CV accuracy)?**  
   Because the mock dataset is generated from 10 distinct condition profiles with mostly disjoint core symptom vocabularies and structured phrasing (`backend/ml/dataset.py:33-164`). Once TF-IDF unigrams and bigrams are extracted on clean inputs, the 10 classes are nearly linearly separable in bag-of-n-grams space, so any well-regularized linear, probabilistic, or tree ensemble classifier solves the clean 5-fold CV split with ~`99.55%` accuracy (`1–2` errors across `442` rows).
2. **If they score the same, why did you pick `LogisticRegression`?**  
   In `backend/ml/train.py:46-51`, `LogisticRegression` ties for the highest CV macro F1 (`0.9955` vs. `RandomForest` `0.9954`), outputs smooth multi-class softmax probabilities via `predict_proba` (whereas `MultinomialNB` over-sharply assumes feature independence and `RandomForest` produces quantized tree-vote fractions and a larger artifact), and runs in sub-millisecond time.
3. **Why does accuracy drop from `99.10%` on clean test data to `87.39%` on noisy test data?**  
   `perturb_test_inputs()` drops one true symptom and injects one unrelated symptom per test row. Removing a symptom reduces positive TF-IDF weight for the true class while the injected symptom activates weights for a competing condition—pushing ~12% of samples out of Top-1, though **Top-3 accuracy stays at `98.20%`**, showing why surfacing at least 3 conditions is clinically useful.
4. **How do you guarantee zero training/serving preprocessing skew?**  
   Both `backend/ml/dataset.py:276` (via `deduplicate_dataset` called by `train.py`) and `backend/app/predictor.py:109` call the exact same `clean_symptoms()` function from `backend/ml/preprocessing.py`.
5. **Why did you deduplicate the dataset before `train_test_split`?**  
   Without deduplication, `600` synthetic samples contained `47` duplicates, causing `15/120` (`12.5%`) held-out test rows to appear verbatim in `X_train`. Deduplicating on `clean_symptom_text()` reduced the dataset to `553` unique rows with `0` exact train/test overlap.
6. **How do `"Please enter at least one symptom"` and `"Unable to predict conditions at this time"` differ?**  
   Empty/whitespace/comma-only submissions fail `PredictRequest` validation (`schemas.py:51-61`) and return `422` `"Please enter at least one symptom"`. Non-empty inputs that contain only modifier words (`"mild"`), non-alphabetic text (`"123"`), zero TF-IDF vocabulary hits (`nnz == 0`), or `max_prob < 0.14`, or missing/broken model artifacts raise `PredictionUnavailableError` (`predictor.py:110-139`) and return `422` `"Unable to predict conditions at this time"`.
7. **Why use `normalize_symptom_list()` in `schemas.py` instead of `clean_symptoms()`?**  
   If `schemas.py` stripped modifier words before validation, submitting `["mild"]` would raise `"Please enter at least one symptom"` even though the user *did* enter text. Keeping `normalize_symptom_list()` for empty-form validation and `clean_symptoms()` inside `predictor.py` routes `["mild"]` to `"Unable to predict conditions at this time"`.
8. **Why does `detect_emergency_symptoms()` check raw chunks as well as `clean_symptoms()`?**  
   `clean_symptoms()` strips `"severe"` and `"sudden"` (`MODIFIER_WORDS`), which would turn `"severe bleeding"` into `"bleeding"`. Scanning normalized raw phrases alongside cleaned phrases ensures `"severe bleeding"`, `"sudden severe headache"`, `"chest pain"`, and `"shortness of breath"` all trigger `"emergency": true`.
9. **How is `serve_spa` protected against path traversal?**  
   `backend/app/main.py:138-148` resolves `dist_root = FRONTEND_DIST_DIR.resolve()` and `candidate = (dist_root / full_path).resolve()`, raising HTTP `404` if `not candidate.is_relative_to(dist_root)`. This blocks encoded traversal payloads such as `/%2e%2e/%2e%2e/pyproject.toml`.
10. **What are the main limitations if this were moved toward real clinical use?**  
    The model uses synthetic profiles across only 10 conditions, lacks typo/synonym fuzzy matching (`"fevr"` returns `Unable to predict...`), outputs uncalibrated softmax probabilities rather than true disease prevalence, and stores saved reports in browser `localStorage` rather than an authenticated, encrypted backend.
