"""Model training and evaluation script for HealthTrack AI.

Trains a TF-IDF + Logistic Regression symptom classifier on the mock dataset,
compares it against a Multinomial Naive Bayes baseline via 5-fold stratified
cross-validation, evaluates held-out test metrics (including Top-3 accuracy),
and exports the serialized model and evaluation report to backend/ml/artifacts/.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from backend.ml.dataset import (
    CONDITION_METADATA,
    generate_mock_dataset,
    get_symptom_catalog,
    load_or_create_dataset,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
CATALOG_PATH = ARTIFACTS_DIR / "symptom_catalog.json"


def build_pipeline(classifier: Any) -> Pipeline:
    """Create a text classification pipeline for symptom phrases."""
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


def train_and_evaluate(
    samples_per_condition: int = 60,
    seed: int = 42,
    regenerate_dataset: bool = False,
) -> Dict[str, Any]:
    """Train the symptom prediction model, evaluate it, and save artifacts."""
    if regenerate_dataset:
        texts, labels = generate_mock_dataset(
            samples_per_condition=samples_per_condition,
            seed=seed,
            save_csv=True,
        )
    else:
        texts, labels = load_or_create_dataset(
            samples_per_condition=samples_per_condition,
            seed=seed,
        )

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
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_summary: Dict[str, Dict[str, float]] = {}

    for name, pipeline in candidates.items():
        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
        cv_summary[name] = {
            "cv_accuracy_mean": round(float(np.mean(scores)), 4),
            "cv_accuracy_std": round(float(np.std(scores)), 4),
        }

    # Select Logistic Regression as primary model if tied/strong, or best CV accuracy
    best_name = max(
        cv_summary.keys(),
        key=lambda k: cv_summary[k]["cv_accuracy_mean"],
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

    # Retrain chosen architecture on full dataset for final production artifact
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
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_size": len(texts),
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
        f"Trained {summary['model_name']} on {summary['dataset_size']} samples | "
        f"Test Accuracy: {summary['test_metrics']['accuracy']:.2%} | "
        f"Top-3 Accuracy: {summary['test_metrics']['top_3_accuracy']:.2%}"
    )
