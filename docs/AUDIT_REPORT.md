# HealthTrack AI — Independent Technical Audit Report

**Audit Date:** 2026-12-06  
**Scope:** Full read-only technical, ML, security, testing, documentation, and UX audit against the project requirements and grading rubric. No source files were modified during this audit.

---

## 1. Executive Summary

HealthTrack AI is a functional, cleanly structured FastAPI + scikit-learn + React/TypeScript web application that meets all 5 core functional requirements (exact validation messages, real ML inference with `predict_proba`, >=3 ranked results, save/export persistence, and graceful error fallback). However, the underlying ML model is trained on a **synthetic, hardcoded-profile mock dataset** (`600` rows, `553` unique strings) with **12.5% exact-string train/test leakage** (`15/120` test rows appear verbatim in the training split), yielding an artificially inflated `100.00%` test accuracy. More critically for a healthcare tool, the model produces **false-positive predictions on non-symptom modifier words** (e.g., `"mild"` yields `40.1% Common Cold`) and lacks **emergency red-flag triage** (e.g., `"chest pain, shortness of breath"` returns `61.0% Acute Bronchitis` at `Moderate` urgency with humidifier advice). There are also minor gaps in README cross-platform accuracy, missing test coverage tooling, dev-dependency npm advisories (`3` Vitest/tinypool vulnerabilities), and SPA URL refresh handling.

---

## 2. Project Map & Clean-State Run Audit

### Directory Tree (excluding `.git`, `node_modules`, `.venv`, `__pycache__`, `.pytest_cache`, `dist`)

```text
[F] .gitignore
[D] backend
  [D] app
    [F] __init__.py
    [F] main.py
    [F] predictor.py
    [F] schemas.py
  [D] ml
    [F] __init__.py
    [D] artifacts
      [F] metrics.json
      [F] model.joblib
      [F] symptom_catalog.json
    [D] data
      [F] mock_symptoms_dataset.csv
    [F] dataset.py
    [F] train.py
  [F] requirements.txt
  [D] tests
    [F] __init__.py
    [F] test_api.py
    [F] test_ml.py
[D] frontend
  [F] index.html
  [F] package-lock.json
  [F] package.json
  [D] src
    [D] __tests__
      [F] App.test.tsx
    [F] App.tsx
    [D] components
      [F] Header.tsx
      [F] ResultsDisplay.tsx
      [F] SavedAssessments.tsx
      [F] SymptomInputForm.tsx
    [F] index.css
    [F] main.tsx
    [D] services
      [F] api.ts
      [F] storage.ts
    [F] setupTests.ts
    [D] types
      [F] health.ts
  [F] tsconfig.json
  [F] tsconfig.tsbuildinfo
  [F] vite.config.ts
[F] pyproject.toml
[F] README.md
```

### Tech Stack, Versions & Entry Points

- **Backend:** Python `3.14.6`, FastAPI `0.165.2`, Uvicorn `0.55.0`, scikit-learn `1.9.1`, Pydantic `2.14.4`, Joblib `1.6.0`, NumPy `2.5.5`, SciPy `1.18.1`, pytest `9.2.0`, httpx `0.29.0` (verified via `backend\.venv\Scripts\python.exe -m pip list`).
- **Frontend:** React `^19.1.0`, React DOM `^19.1.0`, Lucide React `^0.511.0`, Vite `^6.3.5`, TypeScript `^5.8.3`, Vitest `^3.1.3`, Testing Library (`frontend/package.json:12-28`).
- **Entry Points:**
  - ML training: `backend/ml/train.py` (`python -m backend.ml.train`)
  - Backend API (+ production SPA): `backend/app/main.py` (`uvicorn backend.app.main:app`)
  - Frontend SPA: `frontend/src/main.tsx` -> `frontend/src/App.tsx`

### README Run-From-Scratch Verification

- **Clean-room reinstall into a blank environment:** **UNVERIFIED** (audit constraint prohibits modifying workspace files/environments; `backend/.venv` and `frontend/node_modules` were already present).
- **Where README instructions fail or have gaps on this host:**
  1. `README.md:96` instructs `python -m venv backend\.venv`, which **fails** on this Windows system (`Program 'python.exe' failed to run: The file cannot be accessed by the system`, exit code `1`) because `where.exe python` resolves first to the Microsoft Store stub `C:\Users\tejes\AppData\Local\Microsoft\WindowsApps\python.exe` rather than `C:\Users\tejes\AppData\Local\Python\bin\python.exe`.
  2. `README.md:96-98, 115, 124, 207` only provide Windows PowerShell paths (`backend\.venv\Scripts\python.exe`) with no macOS/Linux equivalents (`backend/.venv/bin/python`).
  3. **Live server startup verified:** Running `backend\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001` served `/api/health` (`200 {"status":"ok","model_loaded":true}`), `/results` (`200 index.html`), and `/api/predict`.

---

## 3. Fake/Static vs. Real Audit Table

| Feature | Real or Static/Fake | Evidence |
| --- | --- | --- |
| Request-time ML inference | **Real** | `backend/app/predictor.py:115-126` transforms user text with the loaded `TfidfVectorizer` and computes probabilities via `pipeline.predict_proba([joined_text])[0]`. No lookup table or `if/else` condition routing exists in `predictor.py` or `main.py`. |
| Confidence scores | **Real (uncalibrated raw softmax)** | `backend/app/predictor.py:125, 155-156` reads `pipeline.predict_proba(...)` from `LogisticRegression` and rounds to 4 decimals / 1 decimal percent. Not hardcoded or random. |
| "At least 3 conditions" guarantee | **Real** | Trained model has `10` classes (`backend/ml/artifacts/metrics.json:8-19`). `backend/app/schemas.py:44-49` enforces `3 <= top_k <= 10`, and `backend/app/predictor.py:136-137` slices the top `k = max(3, min(top_k, len(classes)))` sorted probabilities. No dummy padding. |
| Reproducible training script | **Real** | `backend/ml/train.py:57-164` trains and evaluates two pipelines and writes `model.joblib`, `metrics.json`, and `symptom_catalog.json` via `backend\.venv\Scripts\python.exe -m backend.ml.train`. |
| Mock dataset source | **Hybrid (Python-defined profiles -> CSV file)** | `backend/ml/dataset.py:33-164` hardcodes 10 `ConditionProfile` templates in Python; `generate_mock_dataset()` (`lines 187-233`) writes `backend/ml/data/mock_symptoms_dataset.csv` (`601` lines including header), and `load_or_create_dataset()` (`lines 236-257`) reads that CSV when present. `train.py:159` passes `regenerate_dataset=True`, regenerating the CSV on CLI run. |
| TODO / FIXME / placeholder / unused code | **Clean on TODO/FIXME; minor unused CSS & mock test fixtures** | Regex scan across all source files found **0** `TODO`/`FIXME`/`HACK` comments. Test mocks exist appropriately in `frontend/src/__tests__/App.test.tsx:10-50`. **Dead/unused CSS:** `frontend/src/index.css:621-624` defines `.urgency-high`, which is never triggered because all 10 conditions in `backend/ml/dataset.py:38-155` use only `"Low"` or `"Moderate"`. |
| Save results persistence | **Real (client-side `localStorage` + JSON download)** | `frontend/src/services/storage.ts:3-44` stores up to `20` `SavedAssessment` objects under `window.localStorage` key `"healthtrack_saved_assessments_v1"` and retrieves/deletes them in `App.tsx:30-32, 97-104` and `SavedAssessments.tsx:44-93`. `exportAssessmentAsJson` (`storage.ts:46-63`) downloads a `.json` file. No backend database is used, so saved items are browser-local only. |

---

## 4. Requirement-by-Requirement Verification

| Requirement | Status | Evidence & Exact Behavior Observed |
| --- | --- | --- |
| **1. MUST:** Symptom input form with validation; submitting empty displays exact string `'Please enter at least one symptom'` | **PASS** | Exact string `EMPTY_SYMPTOM_ERROR = "Please enter at least one symptom"` in `backend/app/schemas.py:10` and `frontend/src/services/api.ts:3`. **Client-side:** `SymptomInputForm.tsx:94-99, 132-135, 205-214` displays it in `<div role="alert">`. **Server-side:** `schemas.py:51-61` + `main.py:69-87`. Live probes returned `422 {"detail":"Please enter at least one symptom"}` for `{"symptoms": []}`, `{"symptoms": "   "}`, and `{"symptoms": " , , "}`. *Minor gap:* Client does not enforce backend's 25-symptom / 1000-char caps (`schemas.py:62-65`), though the server rejects them with 422 and the UI renders the server's message. |
| **2. MUST:** Simple ML model trained on mock dataset returning potential conditions with confidence scores | **PASS** | `backend/ml/train.py:38-124` trains `TfidfVectorizer(ngram_range=(1, 2))` + `LogisticRegression(max_iter=1000, C=2.5)` on `mock_symptoms_dataset.csv`. Live `POST /api/predict` with `["fever", "chills", "body aches"]` returned `200` with ranked predictions and confidence scores (`92.6%`, `0.9%`, `0.9%`). |
| **3. SHOULD:** Results display page showing >=3 potential conditions with confidence scores, plus option to save results | **PASS** | `frontend/src/App.tsx:65-76, 131-138` switches to `/results` rendering `ResultsDisplay.tsx:41-58, 114-172`, which shows `>=3` ranked condition cards (`topK` selector is `3` or `5` in `SymptomInputForm.tsx:277-278`), percentage + progress bar, **Save Results** (`localStorage`), **Export JSON**, and **Print**. |
| **4. SHOULD:** Graceful error handling when model cannot make predictions; displays exact string `'Unable to predict conditions at this time'` | **PASS** | Exact string `PREDICTION_UNAVAILABLE_ERROR = "Unable to predict conditions at this time"` in `backend/app/schemas.py:11` and `frontend/src/services/api.ts:4-5`. Triggered by: (a) non-alphabetic input (`predictor.py:111-112`), (b) zero TF-IDF vocabulary overlap `features.nnz == 0` (`predictor.py:117-118`), (c) `max(probabilities) < 0.14` (`predictor.py:133-134`), (d) missing/corrupt `model.joblib` (`predictor.py:68-79`), or (e) unexpected runtime exceptions (`main.py:125-130`). Live probe `{"symptoms": ["asdfghjkl"]}` and `{"symptoms": ["<script>alert(1)</script>"]}` both returned `422 {"detail":"Unable to predict conditions at this time"}` with no stack trace. *Caveat:* Generic non-symptom words present in the training vocabulary (e.g., `"mild"`, `"pain"`) bypass `nnz == 0` and falsely predict conditions. |
| **5. COULD:** README with how to run, model training overview, and example input/output | **PASS** | `README.md:50-199` covers dataset, CV & test metrics, retrain command, single-server & dev run instructions, usage steps, and JSON input/output examples. Contains minor Windows-only assumption on `python` PATH (`README.md:96`). |

---

## 5. Model Report Card

### Architecture & Preprocessing

- **Algorithm & Library:** `scikit-learn 1.9.1` `Pipeline` (`backend/ml/train.py:38-54`) with `TfidfVectorizer(lowercase=True, ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=1)` and `LogisticRegression(max_iter=1000, C=2.5, random_state=42)`, compared via 5-fold stratified CV against `MultinomialNB(alpha=0.5)`.
- **Justification:** TF-IDF unigrams + bigrams with Logistic Regression is an appropriate baseline for short multi-label symptom text because bigrams preserve clinical phrases (`"sore throat"`, `"painful urination"`) and `LogisticRegression` yields smooth multi-class probabilities.
- **Persistence & Loading:** Serialized via `joblib.dump` to `backend/ml/artifacts/model.joblib` (`74,508` bytes). Loaded **once** at FastAPI startup in `lifespan` (`backend/app/main.py:35-44`) into `app.state.predictor`, not per request. **Security risk:** `joblib.load` uses Python pickle deserialization (`backend/app/predictor.py:72`), which allows arbitrary code execution if `model.joblib` is tampered with.

### Dataset Audit (Observed Directly)

- **Size & Balance:** `600` rows (`601` CSV lines), `10` balanced conditions (`60` rows each), `61` unique catalog symptoms (`backend/ml/dataset.py:33-164`, verified via `load_or_create_dataset()`).
- **Realism & Redundancy:** Clearly synthetic toy data generated from 4 core + 4–5 secondary symptoms and 3 phrase templates per class (`dataset.py:187-233`). Out of `600` total rows, only **`553` are unique strings** (`47` exact duplicates).
- **Train/Test Data Leakage:** In `train.py:75-81` (`test_size=0.2, random_state=42, stratify=labels`), **`15 / 120` (12.5%)** of held-out test strings appear **verbatim** in `X_train`! Even the remaining non-identical test strings are permutations/subsets of the same fixed symptom lists.
- **Unintended Feature Artifact:** `Influenza (Flu)` lists both `"high fever"` (line 52) and `"fever"` (line 53), causing random sampling to emit `"high fever, fever"` and add the spurious bigram `"fever fever"` to the TF-IDF vocabulary (observed in probe `['fever', 'fever', 'chills']`).

### Evaluation Metrics (Executed Live)

Verified from `backend/ml/artifacts/metrics.json` and direct re-execution of the 80/20 split (`seed=42`):

- **5-Fold Stratified CV Accuracy (on 480 train rows):**
  - `logistic_regression`: **99.58%** (std `0.0051`)
  - `multinomial_nb`: **99.38%** (std `0.0083`)
- **Held-Out Test Metrics (on 120 test rows):**
  - Accuracy: **100.00%** (`1.0`)
  - Macro F1: **100.00%** (`1.0`)
  - Top-3 Accuracy: **100.00%** (`1.0`)
  - **Confusion Matrix (10x10):** Perfect diagonal (`12` on every diagonal entry, `0` off-diagonal).
- **Overfitting & Calibration:** The model heavily memorizes the narrow synthetic phrasing (`100%` test accuracy is not representative of real patient text). `predict_proba` produces **uncalibrated softmax probabilities**: `C=2.5` pushes multi-symptom matches to `85%–93%`, while `1`-word generic inputs produce overconfident guesses (e.g., `"mild"` -> `40.1%`, `"sneezing"` -> `49.9%`). Furthermore, `"headache"` alone splits closely between `Migraine` (`24.6%`) and `Tension Headache` (`23.3%`), while `Influenza` gets `13.9%`.

### Concrete Test Inputs (Executed Against Live `SymptomPredictor` & `/api/predict`)

| # | Input | Top 3 Predictions (Condition, Confidence %) | Assessment / Behavior |
| --- | --- | --- | --- |
| 1 | `["fever", "cough"]` | Acute Bronchitis (`31.1%`), Influenza (`29.7%`), Common Cold (`8.2%`) | Plausible given dataset; `cough` weighted heavily toward Bronchitis. |
| 2 | `["headache"]` | Migraine (`24.6%`), Tension Headache (`23.3%`), Influenza (`13.9%`) | Reasonable ambiguity across headache classes. |
| 3 | `["chest pain", "shortness of breath"]` | Acute Bronchitis (`61.0%`), UTI (`6.6%`), Sinusitis (`5.7%`) | **Medical safety flaw:** Red-flag cardiac/pulmonary symptoms yield Moderate-urgency Bronchitis + UTI noise (from `"pain"`). |
| 4 | `["sneezing"]` | Common Cold (`49.9%`), Seasonal Allergies (`16.5%`), Gastroenteritis (`5.2%`) | Top 2 make sense; #3 Gastroenteritis is unrelated softmax tail noise. |
| 5 | `["white patches on tonsils"]` | Strep Throat (`66.6%`), Gastroenteritis (`4.5%`), Acute Bronchitis (`4.0%`) | Strong top-1 match on pathognomonic symptom. |
| 6 | `["asdfgh"]` | `422 {"detail":"Unable to predict conditions at this time"}` | Correct OOV rejection (`nnz == 0`). |
| 7 | `["  FEVER ", "  Body Aches  "]` | Influenza (`85.8%`), Gastroenteritis (`1.9%`), Acute Bronchitis (`1.8%`) | Normalization handles whitespace & casing cleanly. |
| 8 | `["fever", "fever", "chills"]` | Influenza (`61.3%`), Strep Throat (`5.8%`), Gastroenteritis (`5.5%`) | API `schemas.py:28-33` deduplicates case-insensitively before inference. |
| 9 | 22 catalog symptoms (`valid_22`) | Influenza (`36.1%`), UTI (`19.1%`), Seasonal Allergies (`10.0%`) | Handled cleanly (`200 OK`, sorted descending). |
| 10 | 26 catalog symptoms (`over_25`) | `422 {"detail":"Please enter at most 25 symptoms per check"}` | Enforced by `schemas.py:62-63`. |
| 11 | `["fevr"]` (typo) | `422 {"detail":"Unable to predict conditions at this time"}` | No fuzzy/typo tolerance (`nnz == 0`). |
| 12 | `["mild"]` (non-symptom adjective) | Common Cold (`40.1%`), Tension Headache (`11.3%`), Acute Bronchitis (`11.3%`) | **False positive:** non-symptom modifier matches TF-IDF unigram `"mild"`. |
| 13 | `["<script>alert(1)</script>"]` | `422 {"detail":"Unable to predict conditions at this time"}` | Safely rejected; with `"fever"` added, returns `42.4% Influenza` and React escapes `<script>` text. |

*(Note: Reported `confidence_percent` values are rounded to 1 decimal place independently, so top-3 percentages sum only to the partial slice of the 10-class distribution, e.g., `61.0 + 6.6 + 5.7 = 73.3%`, with the remaining `~26.7%` across the other 7 classes.)*

---

## 6. Code Quality, Architecture, Testing, Security & UX Findings

### Architecture & Code Quality
- **Separation of concerns:** Cleanly layered across `backend/ml/` (dataset + training), `backend/app/schemas.py` (validation), `backend/app/predictor.py` (ML wrapper), `backend/app/main.py` (HTTP transport), and `frontend/src/{services,components,types}/`.
- **Type hints & docstrings:** Strong Python type annotations and docstrings throughout `backend/`; TypeScript `strict: true` (`frontend/tsconfig.json:14`) builds with zero errors.
- **Inconsistencies observed:**
  - `backend/app/main.py:109` documents `503` in OpenAPI `responses={...}`, yet `predict_conditions` (`lines 121-130`) only raises `422` or `500`, never `503`.
  - `backend/app/main.py:74-83` defaults any unknown `RequestValidationError` to `EMPTY_SYMPTOM_ERROR`; if `top_k` is `1`, `err_msg` overrides it (`"Input should be greater than or equal to 3"`), which works, though using `err["loc"]` would be cleaner.
  - `frontend/src/App.tsx:23` always initializes `view` to `"form"`, ignoring `window.location.pathname`. Refreshing the browser on `/results` or `/saved` keeps `/results` or `/saved` in the URL bar while silently rendering the home form.

### Testing & Coverage Audit
- **Backend (`backend\.venv\Scripts\python.exe -m pytest -v`):** **17 passed, 0 failed** in `2.40s` (`12` tests in `backend/tests/test_ml.py`, `5` tests in `backend/tests/test_api.py`).
  - *Note:* Running `test_api.py` via `starlette.testclient.TestClient` triggers a `StarletteDeprecationWarning` (`install httpx2 instead`) and hangs inside the Windows sandbox unless socket access is permitted.
- **Frontend (`cd frontend && npm test`):** **3 passed, 0 failed** in `3.07s` (`frontend/src/__tests__/App.test.tsx`).
- **Coverage:** **UNVERIFIED** — neither `pytest-cov`/`coverage` (`WARNING: Package(s) not found: coverage, pytest-cov`) nor `@vitest/coverage-v8` is installed.
- **Requirement coverage by tests:**
  - Req 1 (empty validation): Covered in `test_api.py:25-35` and `App.test.tsx:59-71`.
  - Req 2 (ML predictions + confidence): Covered in `test_ml.py:33-52` and `test_api.py:38-49`.
  - Req 3 (>=3 results + save): Covered in `App.test.tsx:73-117` (mocked API, real `localStorage` state).
  - Req 4 (`Unable to predict...`): Covered in `test_ml.py:55-81`, `test_api.py:52-73`, and `App.test.tsx:119-139`.
  - **Missing tests to add:**
    1. `test_ml.py`: Test `train_and_evaluate()` unconditionally (currently lines `26-29` are skipped inside `if not MODEL_PATH.exists():`!).
    2. `test_api.py`: Boundary tests for `25` vs `26` symptoms, `1000` vs `1001` chars, invalid `top_k` (`2` or `11`), and `500` unexpected exception handler (`main.py:125-130`).
    3. `test_ml.py`: Test non-symptom modifier words (`"mild"`, `"severe"`) and red-flag symptoms (`"chest pain"`).
    4. `App.test.tsx`: Test clicking quick-add suggestion chips, removing a symptom chip, pressing `Enter` to add, clicking `Export JSON` / deleting from `SavedAssessments`, and network failure (`fetch` rejecting).

### Security & Correctness
- **XSS:** Safe. React JSX renders all user inputs as text (`ResultsDisplay.tsx:95-99`); no `dangerouslySetInnerHTML`. Verified `<script>alert(1)</script>` is harmless.
- **CORS (`backend/app/main.py:54-67`):** Restrictive allowlist (`localhost`/`127.0.0.1` ports `5173`, `4173`, `8000`), `allow_credentials=False`.
- **Path Traversal Risk (`backend/app/main.py:138-145`):** `serve_spa` constructs `candidate = FRONTEND_DIST_DIR / full_path` without verifying `candidate.resolve().is_relative_to(FRONTEND_DIST_DIR.resolve())`. Although Starlette normalizes `..` in standard HTTP paths, explicit containment checking is standard defense-in-depth.
- **Rate Limiting / Secrets / Debug:** No rate limiting on `/api/predict` (CPU DoS possible with concurrent 1000-char payloads). No secrets, `.env`, or debug flags committed (`main.py` has no `debug=True`).
- **Dependency Pinning & CVEs:**
  - `backend/requirements.txt:1-7` uses loose lower-bound pins (`>=`) with no lockfile.
  - `frontend/package.json` uses `^` ranges with `package-lock.json`; `npm audit` reported **3 vulnerabilities (1 moderate in `@vitest/mocker <=4.1.11`, 2 critical in `tinypool <=2.1.1`)** affecting `vitest` (dev-only test dependencies, not bundled in `frontend/dist`).
- **Medical Safety & Privacy:** Disclaimer is visible in `ResultsDisplay.tsx:174-177` and `App.tsx:154-157`. Saved health data stays in browser `localStorage` and is not logged on the backend. **Critical gap:** No emergency red-flag warning for acute symptoms like `"chest pain"` or `"shortness of breath"`.

### Documentation & Git Hygiene
- **Documentation (`README.md`):** Thorough and accurate on architecture, model metrics, API examples, and includes a clear **AI Usage Disclosure** (`lines 219-229`). Misses non-Windows commands (`backend/.venv/Scripts/python.exe` only) and fails to warn about Windows Store `python.exe` alias conflicts.
- **Git Hygiene:** Clean 7-commit incremental history on `main` (`ed3bcb4` -> `ab10a77` -> `6c359bf` -> `cfd39cd` -> `1310896` -> `bb9fc11` -> `e6f1fc9`) using conventional commit prefixes (`chore:`, `feat(ml):`, `feat(api):`, `feat(web):`, `test:`, `docs:`). Repo size is tiny (`125.04 KiB`, `67` objects), `.gitignore` properly excludes `.venv`, `node_modules`, `dist`, `.env`, and `*.tsbuildinfo`. *Minor note:* `model.joblib` (`74.5 KB`) and generated `mock_symptoms_dataset.csv` are committed directly; acceptable for a small demo, and author email is `tejes@users.noreply.github.com`.

### UX & Polish (Code & DOM/CSS Audit)
- **Verified via `vitest` jsdom & CSS inspection; live browser viewport screenshot UNVERIFIED.**
- Clean semantic HTML (`<header>`, `<main>`, `<nav>`, `<aside>`, `<article>`), visible `<label>` bindings, `role="alert"` on errors, `role="progressbar"` with `aria-valuenow` on confidence bars, and `@media (max-width: 640px)` + `@media print` rules (`index.css:747-776`).
- **Minor UX flaw:** If a user enters an empty string and clicks `Add`, `SymptomInputForm.tsx:96-98` shows `"Please enter at least one symptom"`, which is helpful, and `input` keeps focusable controls. However, refreshing `/results` loses state without redirecting to `/` (`App.tsx:23`).

---

## 7. Estimated Score per Rubric Category

| Category | Weight | Est. Score | One-Line Justification |
| --- | --- | --- | --- |
| Requirement coverage | 26% | **25 / 26** | All 5 requirements pass with exact error strings, >=3 predictions, and save/export, minus minor modifier-word false positives. |
| Technical explanation | 18% | **15 / 18** | Strong architecture and honest synthetic-data caveat in README, docked slightly for 12.5% train/test overlap and uncalibrated probabilities. |
| Code quality & architecture | 16% | **14 / 16** | Clean separation of concerns and strict typing, with minor issues (SPA path check, `App.tsx` refresh state, unused `.urgency-high`, `503` OpenAPI mismatch). |
| Code walkthrough | 10% | **9 / 10** | Readable, modular files (`dataset.py`, `train.py`, `predictor.py`, `SymptomInputForm.tsx`) that are easy to walk through in 2 minutes. |
| Testing | 9% | **7 / 9** | All 20 tests pass (17 backend + 3 frontend), but `test_training_achieves_strong_evaluation_metrics` skips training when artifact exists and coverage tooling is missing. |
| Security & correctness | 7% | **5 / 7** | Good XSS escaping, CORS, and input bounds, but lacks medical red-flag triage (`chest pain`), explicit `serve_spa` `.resolve()` guard, and has dev-dep `vitest` advisories. |
| Documentation & README | 5% | **4.5 / 5** | Comprehensive README with metrics, examples, and AI disclosure; only lacks Linux/macOS run commands and Windows alias note. |
| Git hygiene | 5% | **5 / 5** | Clean 7-commit conventional history, spotless `.gitignore`, zero junk files or secrets. |
| UX & polish | 4% | **3.5 / 4** | Accessible form, quick-add chips, confidence bars, print/JSON export; minor URL refresh state mismatch on `/results`. |
| **Total** | **100%** | **88 / 100** | Solid, working full-stack ML submission held back mainly by synthetic data leakage, missing red-flag triage, and test-coverage gaps. |

---

## 8. Bugs and Risks (Ranked by Severity)

1. **[High] No emergency red-flag symptom triage (`backend/ml/dataset.py:113-124`, `backend/app/predictor.py:105-163`)**  
   `"chest pain, shortness of breath"` predicts `Acute Bronchitis` (`61.0%`) with `Moderate` urgency and `"Use a humidifier"`.  
   *Fix:* Add a deterministic pre-model red-flag check in `predictor.py` for emergency terms (`chest pain`, `difficulty breathing`, `severe shortness of breath`, `suicidal`, etc.) that prepends an urgent care/911 banner or returns `"High"` urgency guidance.
2. **[High] Train/test exact-string leakage & synthetic memorization (`backend/ml/dataset.py:187-233`, `backend/ml/train.py:75-81`)**  
   `15/120` (`12.5%`) test rows appear verbatim in `X_train` (`553` unique strings out of `600`), inflating test accuracy to `100.00%`.  
   *Fix:* Deduplicate generated samples before splitting (or group/split by distinct symptom templates) and expand natural-language phrasing variations so test metrics measure generalization rather than memorization.
3. **[High] Non-symptom modifier words bypass OOV check (`backend/app/predictor.py:115-134`, `backend/ml/train.py:44-50`)**  
   Inputs like `"mild"` or `"severe"` match TF-IDF unigrams in `model.joblib` and yield `40.1% Common Cold` instead of `"Unable to predict conditions at this time"`.  
   *Fix:* Filter out standalone modifier tokens (`mild`, `severe`, `high`, `thick`, `frequent`) or require at least one matched core symptom noun/phrase before predicting.
4. **[Medium] Skipped training test & missing coverage reporting (`backend/tests/test_ml.py:25-30`)**  
   `if not MODEL_PATH.exists():` skips `train_and_evaluate()` whenever `model.joblib` is already on disk, leaving training untested in normal runs.  
   *Fix:* Run `train_and_evaluate` into `tmp_path` (or with `save=False`) unconditionally in `test_ml.py`, and add `pytest-cov` / `@vitest/coverage-v8`.
5. **[Medium] URL refresh state desync on `/results` and `/saved` (`frontend/src/App.tsx:23, 50-63`)**  
   Refreshing the page while at `/results` renders the Symptom Checker form while keeping `/results` in the browser address bar.  
   *Fix:* Initialize `view` from `window.location.pathname` (redirecting `/results` back to `/` via `window.history.replaceState` when `currentResult` is `null`).
6. **[Medium] Path traversal defense-in-depth missing in SPA handler (`backend/app/main.py:138-145`)**  
   `candidate = FRONTEND_DIST_DIR / full_path` does not verify `candidate.resolve().is_relative_to(FRONTEND_DIST_DIR.resolve())`.  
   *Fix:* Add `resolved = candidate.resolve()` and check `resolved.is_relative_to(FRONTEND_DIST_DIR.resolve())` before serving `FileResponse(resolved)`.
7. **[Medium] Duplicate `"high fever"` / `"fever"` sampling emits `"fever fever"` (`backend/ml/dataset.py:52-53`)**  
   `Influenza` contains both `"high fever"` and `"fever"`, creating a nonsensical bigram `"fever fever"` in the TF-IDF vocabulary.  
   *Fix:* Remove `"fever"` from `Influenza`'s `secondary_symptoms` or deduplicate overlapping terms during sampling.
8. **[Low] `vitest` / `tinypool` dev-dependency advisories (`frontend/package.json:27`)**  
   `npm audit` reports `2` critical (`tinypool <=2.1.1`) and `1` moderate (`@vitest/mocker <=4.1.11`) advisories in dev dependencies.  
   *Fix:* Upgrade `vitest` to a patched release (`>=4.x`/`5.x` compatible with Node 24) and lock exact versions.
9. **[Low] OpenAPI `503` mismatch & Starlette `TestClient` deprecation (`backend/app/main.py:109`, `backend/tests/test_api.py:3`)**  
   `/api/predict` declares `503` in OpenAPI but returns `422`/`500`; `TestClient` emits `StarletteDeprecationWarning` and blocks in restricted loopbacks.  
   *Fix:* Align `responses={422: ..., 500: ...}` in `main.py` and consider `httpx.ASGITransport` for async API tests.
10. **[Low] Unused `.urgency-high` CSS & README Windows-only `python` path (`frontend/src/index.css:621-624`, `README.md:96-98`)**  
    `.urgency-high` is unused (until red-flag triage is added), and README omits macOS/Linux venv activation paths and the Windows `py` launcher fallback.

---

## 9. Prioritized TODO List (Top 10 Fixes by Points per Effort)

1. **Deduplicate dataset & fix `"fever fever"` overlap (`dataset.py`, `train.py`)** — Eliminates 12.5% train/test leakage and makes ML evaluation numbers defensible in technical Q&A.
2. **Add emergency red-flag symptom warning (`predictor.py`, `ResultsDisplay.tsx`)** — Directly covers Medical Safety & exercises `.urgency-high` for `"chest pain"` / `"shortness of breath"`.
3. **Reject standalone modifier words like `"mild"` (`predictor.py`)** — Prevents embarrassing false-positive predictions during live demos.
4. **Unconditionally test `train_and_evaluate` in `test_ml.py` + add boundary/chip/export tests** — Closes the biggest testing gap for the 9% Testing rubric.
5. **Install `pytest-cov` and `@vitest/coverage-v8` and record coverage in README** — Provides concrete coverage metrics for reviewers.
6. **Fix `/results` browser refresh redirect in `App.tsx:23`** — Quick 5-line UX polish fix.
7. **Add `.resolve().is_relative_to(...)` check in `main.py:142`** — 3-line security hardening for `serve_spa`.
8. **Update `README.md` with cross-platform (`macOS/Linux`) commands & Windows `py -3` note** — Ensures any grader can follow the README cleanly.
9. **Align OpenAPI `responses` (`500` vs `503`) in `main.py:109`** — Quick code/docs consistency cleanup.
10. **Pin `backend/requirements.txt` exact versions (`pip freeze` / `pip-compile`) & update `vitest`** — Eliminates `npm audit` warnings and ensures deterministic builds.

---

## 10. Suggested Demo-Video Checklist & Technical Q&A

### On-Screen Demo Checklist (<=10 min, webcam on)
1. **Requirement 1 (Validation):** Click **Analyze Symptoms** with an empty input (and with `"   "`) -> point out the exact `"Please enter at least one symptom"` alert.
2. **Requirement 2 & 3 (ML Prediction + Results + Save):** Enter `"fever, chills, body aches"` (and/or click quick-add chips), submit -> show `/results` with **>=3** ranked conditions (`Influenza (Flu)`, etc.), confidence bars/percentages, care guidance, and medical disclaimer. Click **Save Results**, navigate to **Saved Results**, reopen the saved report, and click **Export JSON**.
3. **Requirement 4 (Graceful Error Handling):** Return to Symptom Checker, enter `"asdfghjkl"` -> show the exact `"Unable to predict conditions at this time"` message without losing form usability.
4. **Code Walkthrough (1–2 min):** Briefly show `backend/ml/dataset.py` -> `backend/ml/train.py` (TF-IDF bigrams + LogisticRegression, 5-fold CV) -> `backend/app/predictor.py` (`nnz == 0` and `min_confidence` guardrails) -> `frontend/src/components/SymptomInputForm.tsx` & `ResultsDisplay.tsx`.

### 5 Likely Reviewer Technical Questions & Accurate Answers
1. **Why TF-IDF + Logistic Regression instead of a neural network or LLM?**  
   With 600 short symptom phrases across 10 classes, TF-IDF (`ngram_range=(1, 2)`) preserves key clinical bigrams like `"sore throat"` and `"painful urination"` with sub-millisecond inference, zero external API cost, and deterministic `predict_proba` outputs without neural overfitting.
2. **How do you prevent the model from guessing on gibberish inputs?**  
   In `backend/app/predictor.py`, `predict()` rejects inputs without at least one 2+ letter alphabetic token, checks `tfidf.transform(...).nnz == 0` (out-of-vocabulary), and verifies `max(probabilities) >= 0.14` (above the `0.10` uniform baseline across 10 classes) before returning predictions.
3. **Why is your test accuracy 100%, and is that realistic?**  
   It is not realistic for real-world clinical data: the dataset is synthetically generated from fixed symptom profiles per condition, and `12.5%` (`15/120`) of test strings appear identically in the training split. In production, we would train on real de-identified EHR/triage corpora and group splits by patient/template.
4. **Why are confidence scores uncalibrated / what do they actually mean?**  
   They are raw multi-class softmax probabilities from `LogisticRegression` (`C=2.5`) conditioned on the 10 mock classes summing to 1.0—not real-world disease prevalence. A single word like `"fever"` can still produce `42.4%` for Influenza simply because it appears prominently in that class's training distribution.
5. **How is saved patient data persisted, and what happens if the server restarts?**  
   Saved assessments live in browser `localStorage` (`healthtrack_saved_assessments_v1`, capped at 20 entries) with JSON export, so no PII/PHI is transmitted to or stored in a backend database; however, clearing browser storage removes saved history.

---

## 11. Draft "AI Usage" Paragraph for README

> **AI Usage Disclosure:** This project was developed with assistance from **Google Antigravity (Gemini 4 Hydrogen)** for initial project scaffolding, synthetic dataset generation (`backend/ml/dataset.py`), the scikit-learn training pipeline (`backend/ml/train.py`), FastAPI endpoints (`backend/app/`), React/TypeScript UI components (`frontend/src/`), automated tests, and documentation. After generation, I ran `backend.ml.train` directly to verify 5-fold cross-validation (`99.58%`) and held-out metrics (`100.00%` on synthetic data), resolved a TypeScript `import.meta.env` build error in `frontend/tsconfig.json`, fixed an accessible button-label conflict in `ResultsDisplay.tsx`, executed all 17 backend `pytest` and 3 frontend `vitest` tests, and manually probed live `/api/predict` responses for empty, valid, out-of-vocabulary, and boundary inputs. An independent audit also identified synthetic train/test string overlap (`12.5%`), lack of emergency red-flag triage (`chest pain`), and false positives on modifier-only inputs (`"mild"`), which are documented as known limitations / next improvements.
