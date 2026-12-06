"""Unit tests for the mock dataset, model training, and symptom predictor."""

from pathlib import Path

import pytest

from backend.app.predictor import PredictionUnavailableError, SymptomPredictor
from backend.app.schemas import PREDICTION_UNAVAILABLE_ERROR
from backend.ml.dataset import CONDITION_PROFILES, generate_mock_dataset
from backend.ml.train import MODEL_PATH, train_and_evaluate


def test_mock_dataset_is_balanced_and_non_empty(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.ml.dataset.DATA_DIR", tmp_path)
    monkeypatch.setattr(
        "backend.ml.dataset.DATASET_CSV_PATH", tmp_path / "mock.csv"
    )
    texts, labels = generate_mock_dataset(samples_per_condition=10, seed=7, save_csv=True)

    assert len(texts) == len(CONDITION_PROFILES) * 10
    assert len(labels) == len(texts)
    assert (tmp_path / "mock.csv").exists()


def test_training_achieves_strong_evaluation_metrics():
    if not MODEL_PATH.exists():
        summary = train_and_evaluate(regenerate_dataset=True)
        assert summary["test_metrics"]["accuracy"] >= 0.85
        assert summary["test_metrics"]["top_3_accuracy"] >= 0.95
    assert MODEL_PATH.exists()


@pytest.mark.parametrize(
    "symptoms,expected_top",
    [
        (["high fever", "body aches", "chills"], "Influenza (Flu)"),
        (["itchy eyes", "sneezing", "runny nose"], "Seasonal Allergies (Allergic Rhinitis)"),
        (["throbbing headache", "sensitivity to light", "nausea"], "Migraine"),
        (["painful urination", "frequent urination", "burning sensation"], "Urinary Tract Infection (UTI)"),
        (["nausea", "vomiting", "diarrhea", "abdominal cramps"], "Gastroenteritis"),
    ],
)
def test_predictor_returns_top_conditions_with_confidence(symptoms, expected_top):
    predictor = SymptomPredictor()
    predictor.load()

    response = predictor.predict(symptoms, top_k=3)
    assert len(response.predictions) >= 3
    assert response.predictions[0].condition == expected_top
    for pred in response.predictions:
        assert 0.0 < pred.confidence <= 1.0
        assert 0.0 < pred.confidence_percent <= 100.0


@pytest.mark.parametrize(
    "invalid_input",
    [
        ["asdfghjkl"],
        ["123456"],
        ["!!! ???"],
        ["purple bicycle rocket"],
    ],
)
def test_predictor_raises_graceful_error_for_unrecognized_symptoms(invalid_input):
    predictor = SymptomPredictor()
    predictor.load()

    with pytest.raises(PredictionUnavailableError) as exc_info:
        predictor.predict(invalid_input)

    assert exc_info.value.message == PREDICTION_UNAVAILABLE_ERROR


def test_predictor_raises_graceful_error_when_model_missing(tmp_path):
    missing_model = Path(tmp_path) / "nonexistent.joblib"
    predictor = SymptomPredictor(model_path=missing_model)

    with pytest.raises(PredictionUnavailableError) as exc_info:
        predictor.predict(["fever"])

    assert exc_info.value.message == PREDICTION_UNAVAILABLE_ERROR
