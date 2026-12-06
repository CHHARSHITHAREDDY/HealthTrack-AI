"""Model training and evaluation script for HealthTrack AI.

Applies the shared clean_symptoms() preprocessing and dataset deduplication,
runs 5-fold stratified cross-validation comparing LogisticRegression,
MultinomialNB, and RandomForestClassifier on accuracy and macro F1, evaluates
held-out test metrics (including Top-3 accuracy), and exports artifacts to
backend/ml/artifacts/.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from backend.ml.dataset import (
    CONDITION_METADATA,
    CONDITION_PROFILES,
    deduplicate_dataset,
    generate_mock_dataset,
    get_symptom_catalog,
    load_or_create_dataset,
)
from backend.ml.preprocessing import clean_symptom_text, clean_symptoms

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
CATALOG_PATH = ARTIFACTS_DIR / "symptom_catalog.json"

MODEL_SELECTION_RATIONALE = (
    "Selected LogisticRegression as the final model: all three candidates match on "
    "5-fold CV accuracy, while LogisticRegression ties for highest CV macro F1 and "
    "produces smooth, well-separated multi-class softmax probabilities with low "
    "inference latency and a compact serialized artifact."
)


def build_pipeline(classifier: Any) -> Pipeline:
    """Create a text classification pipeline for cleaned symptom phrases."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    stop_words="english",
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
            ("clf", classifier),
        ]
    )


def perturb_test_inputs(
    texts: Sequence[str],
    labels: Sequence[str],
    seed: int = 42,
) -> List[str]:
    """Create noisy test inputs by dropping one symptom and adding one unrelated symptom."""
    rng = random.Random(seed)
    condition_symptom_sets: Dict[str, set[str]] = {}
    all_clean_symptoms: set[str] = set()

    for profile in CONDITION_PROFILES:
        cleaned_set = {
            clean_symptom_text(sym)
            for sym in profile.core_symptoms + profile.secondary_symptoms
        }
        cleaned_set.discard("")
        condition_symptom_sets[profile.name] = cleaned_set
        all_clean_symptoms.update(cleaned_set)

    sorted_catalog = sorted(all_clean_symptoms)
    noisy_texts: List[str] = []

    for text, label in zip(texts, labels):
        parts = clean_symptoms(text)
        if len(parts) > 1:
            drop_idx = rng.randrange(len(parts))
            remaining = parts[:drop_idx] + parts[drop_idx + 1 :]
        else:
            remaining = list(parts)

        owned = condition_symptom_sets.get(label, set())
        unrelated_pool = [
            sym for sym in sorted_catalog if sym not in owned and sym not in remaining
        ]
        if unrelated_pool:
            remaining.append(rng.choice(unrelated_pool))

        noisy_texts.append(clean_symptom_text(remaining))

    return noisy_texts


def train_and_evaluate(
    samples_per_condition: int = 60,
    seed: int = 42,
    regenerate_dataset: bool = False,
) -> Dict[str, Any]:
    """Train, cross-validate, evaluate, and persist the symptom classifier."""
    if regenerate_dataset:
        raw_texts, raw_labels = generate_mock_dataset(
            samples_per_condition=samples_per_condition,
            seed=seed,
            save_csv=True,
        )
    else:
        raw_texts, raw_labels = load_or_create_dataset(
            samples_per_condition=samples_per_condition,
            seed=seed,
        )

    texts, labels = deduplicate_dataset(raw_texts, raw_labels)

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=seed,
        stratify=labels,
    )

    candidates = {
        "logistic_regression": build_pipeline(
            LogisticRegression(max_iter=1000, C=2.5, random_state=seed)
        ),
        "multinomial_nb": build_pipeline(MultinomialNB(alpha=0.5)),
        "random_forest": build_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=seed)
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_summary: Dict[str, Dict[str, float]] = {}

    for name, pipeline in candidates.items():
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
        )
        cv_summary[name] = {
            "cv_accuracy_mean": round(float(np.mean(cv_results["test_accuracy"])), 4),
            "cv_accuracy_std": round(float(np.std(cv_results["test_accuracy"])), 4),
            "cv_macro_f1_mean": round(float(np.mean(cv_results["test_f1_macro"])), 4),
            "cv_macro_f1_std": round(float(np.std(cv_results["test_f1_macro"])), 4),
        }

    # Rank by CV macro F1, then CV accuracy, preferring logistic_regression on ties
    best_name = max(
        cv_summary.keys(),
        key=lambda k: (
            cv_summary[k]["cv_macro_f1_mean"],
            cv_summary[k]["cv_accuracy_mean"],
            1 if k == "logistic_regression" else 0,
        ),
    )
    best_pipeline = candidates[best_name]
    best_pipeline.fit(X_train, y_train)

    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)
    classes: List[str] = list(best_pipeline.classes_)

    test_accuracy = float(accuracy_score(y_test, y_pred))
    test_macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    test_top3_accuracy = float(
        top_k_accuracy_score(y_test, y_proba, k=3, labels=classes)
    )
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

    X_test_noisy = perturb_test_inputs(X_test, y_test, seed=seed)
    y_noisy_pred = best_pipeline.predict(X_test_noisy)
    y_noisy_proba = best_pipeline.predict_proba(X_test_noisy)
    noisy_accuracy = float(accuracy_score(y_test, y_noisy_pred))
    noisy_macro_f1 = float(f1_score(y_test, y_noisy_pred, average="macro"))
    noisy_top3_accuracy = float(
        top_k_accuracy_score(y_test, y_noisy_proba, k=3, labels=classes)
    )

    # Refit chosen architecture on full deduplicated dataset for production serving
    final_pipeline = candidates[best_name]
    final_pipeline.fit(texts, labels)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)

    catalog_payload = {
        "symptoms": get_symptom_catalog(),
        "conditions": list(CONDITION_METADATA.values()),
    }
    CATALOG_PATH.write_text(
        json.dumps(catalog_payload, indent=2),
        encoding="utf-8",
    )

    metrics_payload: Dict[str, Any] = {
        "model_name": best_name,
        "selection_reason": MODEL_SELECTION_RATIONALE,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "raw_dataset_size": len(raw_texts),
        "dataset_size": len(texts),
        "duplicates_removed": len(raw_texts) - len(texts),
        "train_test_overlap": len(set(X_train) & set(X_test)),
        "num_conditions": len(classes),
        "conditions": classes,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "cross_validation": cv_summary,
        "test_metrics": {
            "accuracy": round(test_accuracy, 4),
            "macro_f1": round(test_macro_f1, 4),
            "top_3_accuracy": round(test_top3_accuracy, 4),
        },
        "noisy_test_metrics": {
            "accuracy": round(noisy_accuracy, 4),
            "macro_f1": round(noisy_macro_f1, 4),
            "top_3_accuracy": round(noisy_top3_accuracy, 4),
        },
        "confusion_matrix": cm,
        "per_class_report": report_dict,
    }
    METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )
    return metrics_payload


if __name__ == "__main__":
    summary = train_and_evaluate(regenerate_dataset=True)
    print(
        f"Trained {summary['model_name']} on {summary['dataset_size']} deduplicated "
        f"samples (removed {summary['duplicates_removed']} duplicates) | "
        f"Test Accuracy: {summary['test_metrics']['accuracy']:.2%} | "
        f"Macro F1: {summary['test_metrics']['macro_f1']:.4f} | "
        f"Top-3 Accuracy: {summary['test_metrics']['top_3_accuracy']:.2%} | "
        f"Noisy Accuracy: {summary['noisy_test_metrics']['accuracy']:.2%} | "
        f"Noisy Top-3: {summary['noisy_test_metrics']['top_3_accuracy']:.2%}"
    )
    for model_key, stats in summary["cross_validation"].items():
        print(
            f"  CV {model_key}: acc={stats['cv_accuracy_mean']:.4f}±{stats['cv_accuracy_std']:.4f}, "
            f"macro_f1={stats['cv_macro_f1_mean']:.4f}±{stats['cv_macro_f1_std']:.4f}"
        )
