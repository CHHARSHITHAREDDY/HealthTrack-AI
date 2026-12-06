"""Unit tests for preprocessing, mock dataset, training, CV, and prediction."""

from pathlib import Path

import pytest

from backend.app.predictor import PredictionUnavailableError, SymptomPredictor
from backend.app.schemas import PREDICTION_UNAVAILABLE_ERROR
from backend.ml.dataset import (
    CONDITION_PROFILES,
    deduplicate_dataset,
    generate_mock_dataset,
)
from backend.ml.preprocessing import clean_symptom_text, clean_symptoms
from backend.ml.train import MODEL_PATH, train_and_evaluate


def test_clean_symptoms_normalizes_splits_drops_modifiers_and_dedupes():
    raw = "  FEVER ,  high fever;\n  Mild   Cough , ,  FEVER\n severe  "
    cleaned = clean_symptoms(raw)
    assert cleaned == ["fever", "cough"]
    assert clean_symptom_text(["  FEVER ", "mild", "Body   Aches", "fever"]) == (
        "fever, body aches"
    )


def test_clean_symptoms_returns_empty_for_modifier_only_input():
    assert clean_symptoms(["mild", "  severe , high  "]) == []


def test_mock_dataset_is_balanced_and_deduplicated(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.ml.dataset.DATA_DIR", tmp_path)
    monkeypatch.setattr(
        "backend.ml.dataset.DATASET_CSV_PATH", tmp_path / "mock.csv"
    )
    texts, labels = generate_mock_dataset(samples_per_condition=15, seed=7, save_csv=True)
    assert len(texts) == len(CONDITION_PROFILES) * 15
    assert (tmp_path / "mock.csv").exists()

    dedup_texts, dedup_labels = deduplicate_dataset(
        ["  Fever , chills ", "fever, CHILLS", "headache"],
        ["Influenza (Flu)", "Influenza (Flu)", "Migraine"],
    )
    assert dedup_texts == ["fever, chills", "headache"]
    assert dedup_labels == ["Influenza (Flu)", "Migraine"]


def test_training_and_cv_comparison_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.ml.train.ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr("backend.ml.train.MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr("backend.ml.train.METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr("backend.ml.train.CATALOG_PATH", tmp_path / "catalog.json")

    summary = train_and_evaluate(regenerate_dataset=False)

    assert (tmp_path / "model.joblib").exists()
    assert summary["train_test_overlap"] == 0
    assert summary["duplicates_removed"] > 0
    assert set(summary["cross_validation"].keys()) == {
        "logistic_regression",
        "multinomial_nb",
        "random_forest",
    }
    for stats in summary["cross_validation"].values():
        assert "cv_accuracy_mean" in stats and "cv_accuracy_std" in stats
        assert "cv_macro_f1_mean" in stats and "cv_macro_f1_std" in stats
    assert summary["test_metrics"]["accuracy"] >= 0.85
    assert summary["test_metrics"]["macro_f1"] >= 0.85
    assert summary["test_metrics"]["top_3_accuracy"] >= 0.95
    assert "noisy_test_metrics" in summary
    assert 0.50 <= summary["noisy_test_metrics"]["accuracy"] <= 1.0
    assert summary["noisy_test_metrics"]["top_3_accuracy"] >= 0.85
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
        ["mild"],
        ["severe, high"],
    ],
)
def test_predictor_raises_graceful_error_for_unrecognized_or_modifier_only_input(
    invalid_input,
):
    predictor = SymptomPredictor()
    predictor.load()

    with pytest.raises(PredictionUnavailableError) as exc_info:
        predictor.predict(invalid_input)

    assert exc_info.value.message == PREDICTION_UNAVAILABLE_ERROR


def test_predictor_flags_emergency_red_flag_symptoms():
    predictor = SymptomPredictor()
    predictor.load()

    response = predictor.predict(["chest pain", "shortness of breath"], top_k=3)
    assert response.emergency is True
    assert "chest pain" in response.emergency_symptoms
    assert "shortness of breath" in response.emergency_symptoms
    assert response.emergency_message is not None
    assert len(response.predictions) >= 3

    normal = predictor.predict(["runny nose", "sneezing"], top_k=3)
    assert normal.emergency is False
    assert normal.emergency_symptoms == []


def test_predictor_raises_graceful_error_when_model_missing(tmp_path):
    missing_model = Path(tmp_path) / "nonexistent.joblib"
    predictor = SymptomPredictor(model_path=missing_model)

    with pytest.raises(PredictionUnavailableError) as exc_info:
        predictor.predict(["fever"])

    assert exc_info.value.message == PREDICTION_UNAVAILABLE_ERROR
