"""Mock symptom-to-condition dataset generator and loader for HealthTrack AI.

Generates a deterministic, clinically grounded mock dataset of symptom
descriptions mapped to 10 common primary-care conditions, along with condition
metadata (descriptions, care guidance, urgency notes, and canonical symptom tags).
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from backend.ml.preprocessing import clean_symptom_text

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET_CSV_PATH = DATA_DIR / "mock_symptoms_dataset.csv"


@dataclass(frozen=True)
class ConditionProfile:
    """Profile describing a health condition and its typical symptom distribution."""

    name: str
    description: str
    guidance: str
    urgency: str
    core_symptoms: Tuple[str, ...]
    secondary_symptoms: Tuple[str, ...]
    phrase_templates: Tuple[str, ...]


CONDITION_PROFILES: Tuple[ConditionProfile, ...] = (
    ConditionProfile(
        name="Common Cold",
        description="A mild viral upper respiratory infection affecting the nose and throat.",
        guidance="Rest, stay hydrated, and consider over-the-counter saline sprays or throat lozenges.",
        urgency="Low",
        core_symptoms=("runny nose", "sneezing", "sore throat", "nasal congestion"),
        secondary_symptoms=("mild cough", "mild fatigue", "watery eyes", "mild headache"),
        phrase_templates=(
            "stuffed nose and sneezing with a scratchy throat",
            "mild cough, runny nose, and feeling a bit tired",
            "nasal congestion with sore throat and sneezing",
        ),
    ),
    ConditionProfile(
        name="Influenza (Flu)",
        description="An acute viral respiratory illness characterized by sudden systemic symptoms.",
        guidance="Rest, drink plenty of fluids, and consult a clinician early if high risk or worsening.",
        urgency="Moderate",
        core_symptoms=("high fever", "body aches", "chills", "fatigue"),
        secondary_symptoms=("dry cough", "headache", "sore throat", "loss of appetite", "fever"),
        phrase_templates=(
            "sudden high fever, chills, and severe body aches",
            "exhausted with muscle pain, fever, and dry cough",
            "chills, headache, fatigue, and sore muscles",
        ),
    ),
    ConditionProfile(
        name="Seasonal Allergies (Allergic Rhinitis)",
        description="An immune reaction to airborne allergens such as pollen, dust, or pet dander.",
        guidance="Minimize allergen exposure and ask a pharmacist or doctor about antihistamines.",
        urgency="Low",
        core_symptoms=("itchy eyes", "sneezing", "runny nose", "itchy throat"),
        secondary_symptoms=("nasal congestion", "watery eyes", "sinus pressure", "mild fatigue"),
        phrase_templates=(
            "itchy watery eyes with constant sneezing and runny nose",
            "allergy flare up with itchy throat and nasal congestion",
            "sneezing fits, itchy eyes, and clear runny nose",
        ),
    ),
    ConditionProfile(
        name="Migraine",
        description="A neurological headache disorder often accompanied by sensory sensitivity and nausea.",
        guidance="Rest in a quiet, dark room, hydrate, and discuss recurring episodes with a doctor.",
        urgency="Moderate",
        core_symptoms=("throbbing headache", "sensitivity to light", "nausea", "sensitivity to sound"),
        secondary_symptoms=("blurred vision", "dizziness", "vomiting", "one-sided headache"),
        phrase_templates=(
            "severe throbbing one-sided headache with nausea and light sensitivity",
            "pounding headache, blurred vision, and sensitivity to sound",
            "migraine pain with dizziness, nausea, and bright light bothers eyes",
        ),
    ),
    ConditionProfile(
        name="Gastroenteritis",
        description="Inflammation of the stomach and intestines, commonly caused by a viral or bacterial bug.",
        guidance="Prioritize oral rehydration with electrolytes and seek care if unable to keep fluids down.",
        urgency="Moderate",
        core_symptoms=("nausea", "vomiting", "diarrhea", "abdominal cramps"),
        secondary_symptoms=("low-grade fever", "loss of appetite", "dehydration", "fatigue"),
        phrase_templates=(
            "stomach cramps with diarrhea, nausea, and vomiting",
            "upset stomach, frequent diarrhea, and loss of appetite",
            "abdominal pain, vomiting, and feeling dehydrated",
        ),
    ),
    ConditionProfile(
        name="Streptococcal Pharyngitis (Strep Throat)",
        description="A bacterial throat infection causing painful swallowing and swollen tonsils.",
        guidance="See a healthcare provider for a rapid strep test to confirm whether antibiotics are needed.",
        urgency="Moderate",
        core_symptoms=("severe sore throat", "painful swallowing", "fever", "swollen lymph nodes"),
        secondary_symptoms=("white patches on tonsils", "headache", "loss of appetite", "sore throat"),
        phrase_templates=(
            "severe sore throat, painful swallowing, and fever",
            "swollen neck glands, white patches on tonsils, and throat pain",
            "pain when swallowing with high fever and swollen lymph nodes",
        ),
    ),
    ConditionProfile(
        name="Acute Bronchitis",
        description="Inflammation of the bronchial tubes causing persistent coughing and mucus production.",
        guidance="Use a humidifier, stay hydrated, and seek medical care if breathing becomes difficult.",
        urgency="Moderate",
        core_symptoms=("persistent cough", "chest congestion", "mucus production", "wheezing"),
        secondary_symptoms=("shortness of breath", "fatigue", "mild fever", "chest tightness", "cough"),
        phrase_templates=(
            "persistent wet cough with chest congestion and wheezing",
            "coughing up mucus with chest tightness and mild shortness of breath",
            "deep chest cough, fatigue, and wheezing sound",
        ),
    ),
    ConditionProfile(
        name="Urinary Tract Infection (UTI)",
        description="A bacterial infection in the urinary tract affecting the bladder or urethra.",
        guidance="Drink water and consult a healthcare provider promptly for urinalysis and treatment.",
        urgency="Moderate",
        core_symptoms=("painful urination", "frequent urination", "burning sensation", "pelvic pain"),
        secondary_symptoms=("cloudy urine", "urgency to urinate", "lower abdominal pain", "mild fever"),
        phrase_templates=(
            "burning sensation and pain during frequent urination",
            "pelvic discomfort, cloudy urine, and constant urge to urinate",
            "painful urination with lower abdominal pain",
        ),
    ),
    ConditionProfile(
        name="Tension Headache",
        description="The most common type of headache, typically felt as a dull, tight band around the head.",
        guidance="Take breaks from screens, manage stress, stretch neck muscles, and stay hydrated.",
        urgency="Low",
        core_symptoms=("dull headache", "tightness around forehead", "neck stiffness", "shoulder tension"),
        secondary_symptoms=("mild fatigue", "scalp tenderness", "headache", "trouble concentrating"),
        phrase_templates=(
            "dull aching headache with tight band around forehead and neck stiffness",
            "shoulder tension and persistent mild headache after screen time",
            "pressure around temples with stiff neck and fatigue",
        ),
    ),
    ConditionProfile(
        name="Sinusitis",
        description="Inflammation or infection of the sinus cavities causing facial pressure and congestion.",
        guidance="Try warm compresses, steam inhalation, and consult a clinician if symptoms last over 10 days.",
        urgency="Low",
        core_symptoms=("sinus pressure", "facial pain", "nasal congestion", "thick nasal discharge"),
        secondary_symptoms=("headache", "reduced sense of smell", "toothache", "post-nasal drip", "fatigue"),
        phrase_templates=(
            "facial pain and pressure around cheeks with blocked nose",
            "sinus headache, thick nasal discharge, and reduced sense of smell",
            "nasal congestion with post-nasal drip and upper tooth pressure",
        ),
    ),
)

CONDITION_METADATA: Dict[str, Dict[str, object]] = {
    profile.name: {
        "name": profile.name,
        "description": profile.description,
        "guidance": profile.guidance,
        "urgency": profile.urgency,
        "common_symptoms": list(profile.core_symptoms + profile.secondary_symptoms[:2]),
    }
    for profile in CONDITION_PROFILES
}


def get_symptom_catalog() -> List[str]:
    """Return a sorted list of unique canonical symptoms for UI autocomplete/chips."""
    symptoms = set()
    for profile in CONDITION_PROFILES:
        symptoms.update(profile.core_symptoms)
        symptoms.update(profile.secondary_symptoms)
    return sorted(symptoms)


def generate_mock_dataset(
    samples_per_condition: int = 60,
    seed: int = 42,
    save_csv: bool = True,
) -> Tuple[List[str], List[str]]:
    """Generate a balanced, deterministic mock dataset of symptoms and conditions.

    Each sample combines 2-4 core symptoms and 0-2 secondary symptoms (with
    occasional natural-language phrase templates) so the trained classifier learns
    both structured symptom lists and free-text descriptions.
    """
    rng = random.Random(seed)
    texts: List[str] = []
    labels: List[str] = []

    for profile in CONDITION_PROFILES:
        for idx in range(samples_per_condition):
            # Mix structured symptom combinations and natural phrasing
            if idx % 5 == 0:
                base_phrase = rng.choice(profile.phrase_templates)
                extra = rng.choice(profile.secondary_symptoms)
                symptom_text = f"{base_phrase}, {extra}"
            else:
                num_core = rng.randint(2, len(profile.core_symptoms))
                num_secondary = rng.randint(0, 2)
                chosen = list(rng.sample(profile.core_symptoms, k=num_core))
                if num_secondary > 0:
                    chosen.extend(rng.sample(profile.secondary_symptoms, k=num_secondary))
                rng.shuffle(chosen)
                separator = ", " if idx % 2 == 0 else " and "
                if separator == " and " and len(chosen) > 2:
                    symptom_text = ", ".join(chosen[:-1]) + " and " + chosen[-1]
                else:
                    symptom_text = separator.join(chosen)

            texts.append(symptom_text)
            labels.append(profile.name)

    if save_csv:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with DATASET_CSV_PATH.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["symptoms", "condition"])
            for text, label in zip(texts, labels):
                writer.writerow([text, label])

    return texts, labels


def load_or_create_dataset(
    samples_per_condition: int = 60,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Load the mock dataset CSV if present, otherwise generate and persist it."""
    if DATASET_CSV_PATH.exists():
        texts: List[str] = []
        labels: List[str] = []
        with DATASET_CSV_PATH.open("r", newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                if row.get("symptoms") and row.get("condition"):
                    texts.append(row["symptoms"])
                    labels.append(row["condition"])
        if texts:
            return texts, labels

    return generate_mock_dataset(
        samples_per_condition=samples_per_condition,
        seed=seed,
        save_csv=True,
    )


def deduplicate_dataset(
    texts: List[str],
    labels: List[str],
) -> Tuple[List[str], List[str]]:
    """Clean each sample with clean_symptom_text() and drop duplicate entries.

    Deduplicating on the canonical cleaned text ensures identical symptom
    representations cannot leak across train and test splits.
    """
    dedup_texts: List[str] = []
    dedup_labels: List[str] = []
    seen = set()

    for text, label in zip(texts, labels):
        cleaned = clean_symptom_text(text)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        dedup_texts.append(cleaned)
        dedup_labels.append(label)

    return dedup_texts, dedup_labels
