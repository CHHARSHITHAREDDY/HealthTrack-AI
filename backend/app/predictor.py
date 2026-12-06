"""Prediction service wrapping the trained scikit-learn symptom pipeline."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from backend.app.schemas import (
    PREDICTION_UNAVAILABLE_ERROR,
    ConditionPrediction,
    PredictResponse,
)
from backend.ml.dataset import CONDITION_METADATA, get_symptom_catalog
from backend.ml.preprocessing import clean_symptoms, detect_emergency_symptoms

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "ml" / "artifacts"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
DEFAULT_METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

MEDICAL_DISCLAIMER = (
    "HealthTrack AI provides informational suggestions based on a mock dataset "
    "and is not a medical diagnosis. Always consult a qualified healthcare "
    "provider for medical advice, diagnosis, or treatment."
)

# Minimum TF-IDF / probability requirements for a valid prediction.
# With 10 balanced classes, uniform random chance is 0.10.
MIN_CONFIDENCE_THRESHOLD = 0.14


class PredictionUnavailableError(Exception):
    """Raised when the model cannot produce a reliable prediction."""

    def __init__(self, message: str = PREDICTION_UNAVAILABLE_ERROR) -> None:
        super().__init__(message)
        self.message = message


class SymptomPredictor:
    """Loads the trained symptom classification model and serves predictions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metrics_path: Path = DEFAULT_METRICS_PATH,
        min_confidence: float = MIN_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.min_confidence = min_confidence
        self._pipeline: Optional[Any] = None
        self._model_name: str = "tfidf_logistic_regression"

    @property
    def is_loaded(self) -> bool:
        """Return True if the model artifact is currently loaded in memory."""
        return self._pipeline is not None

    def load(self) -> None:
        """Load serialized pipeline and optional metrics metadata from disk."""
        if not self.model_path.exists():
            raise PredictionUnavailableError(PREDICTION_UNAVAILABLE_ERROR)

        try:
            self._pipeline = joblib.load(self.model_path)
            if self.metrics_path.exists():
                metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
                self._model_name = str(metrics.get("model_name", self._model_name))
        except Exception as exc:
            logger.exception("Failed to load model artifact from %s", self.model_path)
            self._pipeline = None
            raise PredictionUnavailableError(PREDICTION_UNAVAILABLE_ERROR) from exc

    def _ensure_loaded(self) -> Any:
        if self._pipeline is None:
            self.load()
        return self._pipeline

    def get_catalog(self) -> Dict[str, Any]:
        """Return available symptom suggestions and model summary metadata."""
        metrics: Dict[str, Any] = {}
        if self.metrics_path.exists():
            try:
                metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Could not parse metrics file at %s", self.metrics_path)

        return {
            "symptoms": get_symptom_catalog(),
            "conditions": list(CONDITION_METADATA.values()),
            "model": {
                "name": metrics.get("model_name", self._model_name),
                "dataset_size": metrics.get("dataset_size"),
                "test_metrics": metrics.get("test_metrics"),
            },
        }

    def predict(self, symptoms: List[str], top_k: int = 3) -> PredictResponse:
        """Predict top health conditions for normalized symptom strings."""
        pipeline = self._ensure_loaded()
        cleaned_symptoms = clean_symptoms(symptoms)
        if not cleaned_symptoms:
            raise PredictionUnavailableError(PREDICTION_UNAVAILABLE_ERROR)

        joined_text = ", ".join(cleaned_symptoms)

        # Reject purely numeric or punctuation-only inputs cleanly
        if not re.search(r"[a-zA-Z]{2,}", joined_text):
            raise PredictionUnavailableError(PREDICTION_UNAVAILABLE_ERROR)

        try:
            tfidf = pipeline.named_steps["tfidf"]
            features = tfidf.transform([joined_text])
            if features.nnz == 0:
                raise PredictionUnavailableError(PREDICTION_UNAVAILABLE_ERROR)

            # Extract matched vocabulary n-grams for transparency
            feature_names = tfidf.get_feature_names_out()
            matched_indices = features.nonzero()[1]
            matched_terms = sorted({str(feature_names[idx]) for idx in matched_indices})

            probabilities = pipeline.predict_proba([joined_text])[0]
            classes = list(pipeline.classes_)
        except PredictionUnavailableError:
            raise
        except Exception as exc:
            logger.exception("Unexpected error during symptom inference")
            raise PredictionUnavailableError(PREDICTION_UNAVAILABLE_ERROR) from exc

        if len(probabilities) < 3 or float(np.max(probabilities)) < self.min_confidence:
            raise PredictionUnavailableError(PREDICTION_UNAVAILABLE_ERROR)

        k = max(3, min(top_k, len(classes)))
        top_indices = np.argsort(probabilities)[::-1][:k]

        predictions: List[ConditionPrediction] = []
        for idx in top_indices:
            cond_name = str(classes[idx])
            prob = float(probabilities[idx])
            meta = CONDITION_METADATA.get(
                cond_name,
                {
                    "description": "Potential health condition matched by symptom profile.",
                    "guidance": "Discuss these symptoms with a qualified healthcare provider.",
                    "urgency": "Moderate",
                    "common_symptoms": [],
                },
            )
            predictions.append(
                ConditionPrediction(
                    condition=cond_name,
                    confidence=round(prob, 4),
                    confidence_percent=round(prob * 100.0, 1),
                    description=str(meta["description"]),
                    guidance=str(meta["guidance"]),
                    urgency=str(meta["urgency"]),
                    common_symptoms=list(meta["common_symptoms"]),
                )
            )

        emergency_matches = detect_emergency_symptoms(symptoms)
        is_emergency = len(emergency_matches) > 0
        emergency_message = (
            "Seek urgent medical care / call emergency services immediately if you "
            "are experiencing these warning symptoms."
            if is_emergency
            else None
        )

        return PredictResponse(
            input_symptoms=symptoms,
            matched_terms=matched_terms,
            predictions=predictions,
            model_name=self._model_name,
            disclaimer=MEDICAL_DISCLAIMER,
            emergency=is_emergency,
            emergency_symptoms=emergency_matches,
            emergency_message=emergency_message,
        )
