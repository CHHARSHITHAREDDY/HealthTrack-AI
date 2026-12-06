"""Shared symptom text cleaning and preprocessing utilities.

Used identically by both the offline training pipeline (backend/ml/train.py)
and online inference (backend/app/predictor.py) to prevent training/serving skew.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Union

# Standalone severity/filler modifiers that are not symptoms by themselves.
MODIFIER_WORDS = frozenset(
    {
        "mild",
        "moderate",
        "severe",
        "slight",
        "slightly",
        "very",
        "really",
        "extremely",
        "bad",
        "intense",
        "high",
        "low",
        "chronic",
        "acute",
        "persistent",
        "constant",
        "sudden",
        "bit",
        "feeling",
        "feel",
    }
)

_SPLIT_PATTERN = re.compile(r"[,;\n]+")
_SPACE_PATTERN = re.compile(r"\s+")

EMERGENCY_SYMPTOM_PHRASES = (
    "chest pain",
    "shortness of breath",
    "difficulty breathing",
    "trouble breathing",
    "severe bleeding",
    "heavy bleeding",
    "uncontrolled bleeding",
    "fainting",
    "loss of consciousness",
    "face drooping",
    "slurred speech",
    "arm weakness",
    "sudden severe headache",
    "coughing up blood",
    "seizure",
    "suicidal thoughts",
    "blue lips",
)


def detect_emergency_symptoms(
    raw: Union[str, Sequence[str], Iterable[str]],
) -> List[str]:
    """Identify emergency red-flag symptoms from raw or cleaned symptom input."""
    if isinstance(raw, str):
        parts = _SPLIT_PATTERN.split(raw)
    else:
        parts = []
        for item in raw:
            if isinstance(item, str):
                parts.extend(_SPLIT_PATTERN.split(item))

    normalized_chunks = [
        _SPACE_PATTERN.sub(" ", part.strip().lower()) for part in parts if part.strip()
    ]
    cleaned_chunks = clean_symptoms(raw)
    searchable_text = " , ".join(normalized_chunks + cleaned_chunks)

    matched: List[str] = []
    for phrase in EMERGENCY_SYMPTOM_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", searchable_text):
            matched.append(phrase)
    return matched


def clean_symptoms(raw: Union[str, Sequence[str], Iterable[str]]) -> List[str]:
    """Normalize symptom input consistently across training and prediction.

    Steps:
    1. Split string or sequence items on commas, semicolons, and newlines.
    2. Lowercase, strip surrounding whitespace, and collapse internal spaces.
    3. Remove standalone modifier words from each symptom phrase.
    4. Drop empty strings and deduplicate while preserving original order.
    """
    if isinstance(raw, str):
        raw_parts = _SPLIT_PATTERN.split(raw)
    else:
        raw_parts = []
        for item in raw:
            if isinstance(item, str):
                raw_parts.extend(_SPLIT_PATTERN.split(item))

    cleaned: List[str] = []
    seen = set()
    for part in raw_parts:
        normalized = _SPACE_PATTERN.sub(" ", part.strip().lower())
        if not normalized:
            continue

        # Remove modifier-only tokens inside each phrase
        kept_tokens = [
            token for token in normalized.split(" ") if token not in MODIFIER_WORDS
        ]
        phrase = " ".join(kept_tokens).strip()
        if not phrase:
            continue

        if phrase not in seen:
            seen.add(phrase)
            cleaned.append(phrase)

    return cleaned


def clean_symptom_text(raw: Union[str, Sequence[str], Iterable[str]]) -> str:
    """Return cleaned, deduplicated symptoms joined as a single canonical string."""
    return ", ".join(clean_symptoms(raw))
