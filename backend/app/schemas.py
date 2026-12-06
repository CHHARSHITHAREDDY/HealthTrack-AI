"""Pydantic schemas and input validation for HealthTrack AI."""

from __future__ import annotations

import re
from typing import List, Optional, Union

from pydantic import BaseModel, Field, field_validator

EMPTY_SYMPTOM_ERROR = "Please enter at least one symptom"
PREDICTION_UNAVAILABLE_ERROR = "Unable to predict conditions at this time"


def normalize_symptom_list(raw: Union[str, List[str]]) -> List[str]:
    """Normalize string or list symptom input into clean, non-empty symptom tokens."""
    if isinstance(raw, str):
        parts = re.split(r"[,;\n]+", raw)
    elif isinstance(raw, list):
        parts = []
        for item in raw:
            if not isinstance(item, str):
                continue
            parts.extend(re.split(r"[,;\n]+", item))
    else:
        return []

    cleaned: List[str] = []
    seen = set()
    for part in parts:
        normalized = re.sub(r"\s+", " ", part.strip())
        if normalized and normalized.lower() not in seen:
            seen.add(normalized.lower())
            cleaned.append(normalized)
    return cleaned


class PredictRequest(BaseModel):
    """Request body for condition prediction."""

    symptoms: Union[str, List[str]] = Field(
        ...,
        description="List of symptom strings or comma-separated symptom description.",
    )
    top_k: int = Field(
        default=3,
        ge=3,
        le=10,
        description="Number of top predicted conditions to return (minimum 3).",
    )

    @field_validator("symptoms", mode="before")
    @classmethod
    def validate_symptoms(cls, value: object) -> List[str]:
        if value is None:
            raise ValueError(EMPTY_SYMPTOM_ERROR)
        if not isinstance(value, (str, list)):
            raise ValueError(EMPTY_SYMPTOM_ERROR)

        cleaned = normalize_symptom_list(value)
        if not cleaned:
            raise ValueError(EMPTY_SYMPTOM_ERROR)
        if len(cleaned) > 25:
            raise ValueError("Please enter at most 25 symptoms per check")
        if sum(len(s) for s in cleaned) > 1000:
            raise ValueError("Symptom input exceeds maximum allowed length")
        return cleaned


class ConditionPrediction(BaseModel):
    """Single predicted condition with calibrated confidence and patient guidance."""

    condition: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_percent: float = Field(..., ge=0.0, le=100.0)
    description: str
    guidance: str
    urgency: str
    common_symptoms: List[str]


class PredictResponse(BaseModel):
    """Successful prediction response payload."""

    input_symptoms: List[str]
    matched_terms: List[str]
    predictions: List[ConditionPrediction]
    model_name: str
    disclaimer: str
    emergency: bool = False
    emergency_symptoms: List[str] = Field(default_factory=list)
    emergency_message: Optional[str] = None


class ErrorResponse(BaseModel):
    """Consistent error response payload."""

    detail: str
