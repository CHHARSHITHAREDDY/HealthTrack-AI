"""API endpoint tests for HealthTrack AI FastAPI backend."""

from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.predictor import PredictionUnavailableError, SymptomPredictor
from backend.app.schemas import EMPTY_SYMPTOM_ERROR, PREDICTION_UNAVAILABLE_ERROR


def test_health_and_symptoms_endpoints():
    with TestClient(create_app()) as client:
        health_res = client.get("/api/health")
        assert health_res.status_code == 200
        health_data = health_res.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True

        sym_res = client.get("/api/symptoms")
        assert sym_res.status_code == 200
        sym_data = sym_res.json()
        assert len(sym_data["symptoms"]) >= 20
        assert len(sym_data["conditions"]) == 10


def test_empty_symptom_submission_returns_required_validation_error():
    with TestClient(create_app()) as client:
        for payload in [
            {"symptoms": []},
            {"symptoms": ["", "   "]},
            {"symptoms": "   "},
            {"symptoms": " , , "},
        ]:
            res = client.post("/api/predict", json=payload)
            assert res.status_code == 422
            assert res.json()["detail"] == EMPTY_SYMPTOM_ERROR


def test_valid_symptom_prediction_returns_at_least_three_conditions():
    with TestClient(create_app()) as client:
        res = client.post(
            "/api/predict",
            json={"symptoms": ["fever", "body aches", "chills"], "top_k": 3},
        )
        assert res.status_code == 200
        data = res.json()
        assert len(data["predictions"]) >= 3
        confidences = [p["confidence"] for p in data["predictions"]]
        assert confidences == sorted(confidences, reverse=True)
        assert data["disclaimer"]


def test_emergency_symptoms_return_emergency_flag_with_three_conditions():
    with TestClient(create_app()) as client:
        res = client.post(
            "/api/predict",
            json={"symptoms": ["chest pain", "shortness of breath"]},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["emergency"] is True
        assert "chest pain" in data["emergency_symptoms"]
        assert "shortness of breath" in data["emergency_symptoms"]
        assert len(data["predictions"]) >= 3


def test_unrecognized_symptoms_return_unavailable_prediction_error():
    with TestClient(create_app()) as client:
        for payload in [
            {"symptoms": ["xyzzy unknown token"]},
            {"symptoms": ["mild, severe"]},
        ]:
            res = client.post("/api/predict", json=payload)
            assert res.status_code == 422
            assert res.json()["detail"] == PREDICTION_UNAVAILABLE_ERROR


def test_internal_model_failure_returns_graceful_error():
    class FailingPredictor(SymptomPredictor):
        def load(self) -> None:
            return None

        def predict(self, symptoms, top_k=3):
            raise PredictionUnavailableError(PREDICTION_UNAVAILABLE_ERROR)

    with TestClient(create_app(predictor=FailingPredictor())) as client:
        res = client.post("/api/predict", json={"symptoms": ["fever"]})
        assert res.status_code == 422
        assert res.json()["detail"] == PREDICTION_UNAVAILABLE_ERROR


def test_serve_spa_blocks_path_traversal():
    with TestClient(create_app()) as client:
        for path in [
            "/../pyproject.toml",
            "/../../pyproject.toml",
            "/%2e%2e/%2e%2e/pyproject.toml",
            "/..%2F..%2Fbackend%2Frequirements.txt",
        ]:
            res = client.get(path)
            assert res.status_code in (200, 404)
            assert "pythonpath" not in res.text
            assert "fastapi>=" not in res.text

        encoded_res = client.get("/%2e%2e/%2e%2e/pyproject.toml")
        assert encoded_res.status_code == 404
