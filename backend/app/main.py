"""FastAPI application entry point for HealthTrack AI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.predictor import PredictionUnavailableError, SymptomPredictor
from backend.app.schemas import (
    EMPTY_SYMPTOM_ERROR,
    PREDICTION_UNAVAILABLE_ERROR,
    ErrorResponse,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger(__name__)

FRONTEND_DIST_DIR = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"


def create_app(predictor: SymptomPredictor | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    service = predictor or SymptomPredictor()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = service
        try:
            service.load()
        except PredictionUnavailableError:
            logger.warning(
                "Model artifact not loaded at startup; predictions will fail gracefully "
                "until trained."
            )
        yield

    app = FastAPI(
        title="HealthTrack AI API",
        description="Symptom-to-condition prediction service powered by scikit-learn.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.predictor = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Return clear, user-facing validation errors without leaking internals."""
        message = EMPTY_SYMPTOM_ERROR
        for err in exc.errors():
            err_msg = str(err.get("msg", ""))
            if EMPTY_SYMPTOM_ERROR in err_msg:
                message = EMPTY_SYMPTOM_ERROR
                break
            if err_msg:
                # Strip Pydantic's 'Value error, ' prefix if present
                message = err_msg.replace("Value error, ", "", 1)
                break
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": message},
        )

    @app.get("/api/health")
    def health_check() -> Dict[str, Any]:
        """Return service health and model readiness status."""
        active_predictor: SymptomPredictor = app.state.predictor
        return {
            "status": "ok",
            "model_loaded": active_predictor.is_loaded,
        }

    @app.get("/api/symptoms")
    def get_symptoms() -> Dict[str, Any]:
        """Return canonical symptom suggestions and model evaluation summary."""
        active_predictor: SymptomPredictor = app.state.predictor
        return active_predictor.get_catalog()

    @app.post(
        "/api/predict",
        response_model=PredictResponse,
        responses={
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    def predict_conditions(payload: PredictRequest) -> PredictResponse:
        """Predict potential health conditions for user-supplied symptoms."""
        active_predictor: SymptomPredictor = app.state.predictor
        try:
            return active_predictor.predict(
                symptoms=payload.symptoms,
                top_k=payload.top_k,
            )
        except PredictionUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.message,
            ) from exc
        except Exception as exc:
            logger.exception("Unhandled error in /api/predict")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=PREDICTION_UNAVAILABLE_ERROR,
            ) from exc

    # Serve production frontend bundle if built
    if FRONTEND_DIST_DIR.exists():
        assets_dir = FRONTEND_DIST_DIR / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        dist_root = FRONTEND_DIST_DIR.resolve()

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Endpoint not found")
            candidate = (dist_root / full_path).resolve()
            if not candidate.is_relative_to(dist_root):
                raise HTTPException(status_code=404, detail="Not found")
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(dist_root / "index.html")

    return app


app = create_app()
