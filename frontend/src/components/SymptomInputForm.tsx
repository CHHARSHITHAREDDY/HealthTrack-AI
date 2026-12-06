import { useMemo, useState, type FormEvent, type KeyboardEvent } from "react";
import {
  AlertCircle,
  Loader2,
  Plus,
  Search,
  Sparkles,
  X,
} from "lucide-react";
import { EMPTY_SYMPTOM_ERROR } from "../services/api";

const FALLBACK_SYMPTOMS = [
  "fever",
  "cough",
  "sore throat",
  "runny nose",
  "sneezing",
  "headache",
  "fatigue",
  "body aches",
  "nausea",
  "vomiting",
  "diarrhea",
  "itchy eyes",
  "sinus pressure",
  "chest congestion",
  "painful urination",
  "chills",
];

interface SymptomInputFormProps {
  suggestedSymptoms: string[];
  isLoading: boolean;
  serverError: string | null;
  onClearServerError: () => void;
  onSubmit: (symptoms: string[], topK: number) => Promise<void>;
}

function splitSymptomInput(raw: string): string[] {
  return raw
    .split(/[,;\n]+/)
    .map((item) => item.trim().replace(/\s+/g, " "))
    .filter(Boolean);
}

export function SymptomInputForm({
  suggestedSymptoms,
  isLoading,
  serverError,
  onClearServerError,
  onSubmit,
}: SymptomInputFormProps) {
  const [inputValue, setInputValue] = useState("");
  const [selectedSymptoms, setSelectedSymptoms] = useState<string[]>([]);
  const [topK, setTopK] = useState<number>(3);
  const [validationError, setValidationError] = useState<string | null>(null);

  const catalog = useMemo(
    () => (suggestedSymptoms.length > 0 ? suggestedSymptoms : FALLBACK_SYMPTOMS),
    [suggestedSymptoms]
  );

  const filteredSuggestions = useMemo(() => {
    const query = inputValue.trim().toLowerCase();
    const selectedSet = new Set(selectedSymptoms.map((s) => s.toLowerCase()));
    return catalog
      .filter((item) => !selectedSet.has(item.toLowerCase()))
      .filter((item) => (!query ? true : item.toLowerCase().includes(query)))
      .slice(0, 12);
  }, [catalog, inputValue, selectedSymptoms]);

  const activeError = validationError || serverError;

  const clearErrors = () => {
    if (validationError) setValidationError(null);
    if (serverError) onClearServerError();
  };

  const addSymptoms = (items: string[]) => {
    clearErrors();
    setSelectedSymptoms((prev) => {
      const existing = new Set(prev.map((s) => s.toLowerCase()));
      const next = [...prev];
      for (const item of items) {
        if (!existing.has(item.toLowerCase())) {
          existing.add(item.toLowerCase());
          next.push(item);
        }
      }
      return next;
    });
  };

  const handleAddClick = () => {
    const parsed = splitSymptomInput(inputValue);
    if (parsed.length === 0) {
      setValidationError(EMPTY_SYMPTOM_ERROR);
      return;
    }
    addSymptoms(parsed);
    setInputValue("");
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter" && inputValue.trim().length > 0) {
      event.preventDefault();
      handleAddClick();
    }
  };

  const handleRemoveSymptom = (symptomToRemove: string) => {
    clearErrors();
    setSelectedSymptoms((prev) =>
      prev.filter((item) => item.toLowerCase() !== symptomToRemove.toLowerCase())
    );
  };

  const handleFormSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    clearErrors();

    const pending = splitSymptomInput(inputValue);
    const mergedMap = new Map<string, string>();
    for (const item of [...selectedSymptoms, ...pending]) {
      const key = item.toLowerCase();
      if (!mergedMap.has(key)) {
        mergedMap.set(key, item);
      }
    }
    const combined = Array.from(mergedMap.values());

    if (combined.length === 0) {
      setValidationError(EMPTY_SYMPTOM_ERROR);
      return;
    }

    if (pending.length > 0) {
      setSelectedSymptoms(combined);
      setInputValue("");
    }

    await onSubmit(combined, topK);
  };

  const handleClearAll = () => {
    setSelectedSymptoms([]);
    setInputValue("");
    clearErrors();
  };

  return (
    <section className="card form-card" aria-labelledby="symptom-form-heading">
      <div className="form-header">
        <span className="eyebrow">
          <Sparkles size={14} aria-hidden="true" />
          AI-Assisted Symptom Assessment
        </span>
        <h1 id="symptom-form-heading">How are you feeling today?</h1>
        <p className="lead-copy">
          Enter one or more symptoms below—comma-separated or selected from the
          common symptom tags—to see potential health conditions before your
          doctor visit.
        </p>
      </div>

      <form onSubmit={handleFormSubmit} noValidate>
        <div className="field-group">
          <label htmlFor="symptom-input" className="field-label">
            Describe or add your symptoms
          </label>
          <div className="input-row">
            <div className="input-wrapper">
              <Search size={18} className="input-icon" aria-hidden="true" />
              <input
                id="symptom-input"
                type="text"
                value={inputValue}
                onChange={(e) => {
                  setInputValue(e.target.value);
                  clearErrors();
                }}
                onKeyDown={handleKeyDown}
                placeholder="e.g., fever, body aches, sore throat"
                aria-invalid={Boolean(activeError)}
                aria-describedby={activeError ? "symptom-error" : "symptom-help"}
                disabled={isLoading}
              />
            </div>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleAddClick}
              disabled={isLoading}
            >
              <Plus size={16} aria-hidden="true" />
              Add
            </button>
          </div>
          <p id="symptom-help" className="field-help">
            Press <kbd>Enter</kbd> or click <strong>Add</strong> to build a list,
            or submit directly with comma-separated symptoms.
          </p>
        </div>

        {activeError && (
          <div
            id="symptom-error"
            className="alert-banner alert-error"
            role="alert"
          >
            <AlertCircle size={18} aria-hidden="true" />
            <span>{activeError}</span>
          </div>
        )}

        {selectedSymptoms.length > 0 && (
          <div className="selected-section">
            <div className="section-row">
              <span className="section-caption">
                Selected symptoms ({selectedSymptoms.length})
              </span>
              <button
                type="button"
                className="text-link-btn"
                onClick={handleClearAll}
                disabled={isLoading}
              >
                Clear all
              </button>
            </div>
            <div className="chip-list" aria-label="Selected symptoms">
              {selectedSymptoms.map((symptom) => (
                <span key={symptom} className="chip chip-selected">
                  <span>{symptom}</span>
                  <button
                    type="button"
                    className="chip-remove"
                    onClick={() => handleRemoveSymptom(symptom)}
                    aria-label={`Remove ${symptom}`}
                    disabled={isLoading}
                  >
                    <X size={13} aria-hidden="true" />
                  </button>
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="suggestions-section">
          <span className="section-caption">Quick-add common symptoms</span>
          <div className="chip-list" aria-label="Suggested symptoms">
            {filteredSuggestions.map((symptom) => (
              <button
                key={symptom}
                type="button"
                className="chip chip-suggestion"
                onClick={() => addSymptoms([symptom])}
                disabled={isLoading}
              >
                <Plus size={12} aria-hidden="true" />
                {symptom}
              </button>
            ))}
          </div>
        </div>

        <div className="form-footer">
          <div className="select-group">
            <label htmlFor="result-count">Conditions to display</label>
            <select
              id="result-count"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              disabled={isLoading}
            >
              <option value={3}>Top 3 conditions</option>
              <option value={5}>Top 5 conditions</option>
            </select>
          </div>

          <button
            type="submit"
            className="btn btn-primary btn-lg"
            disabled={isLoading}
          >
            {isLoading ? (
              <>
                <Loader2 size={18} className="spin" aria-hidden="true" />
                Analyzing Symptoms...
              </>
            ) : (
              "Analyze Symptoms"
            )}
          </button>
        </div>
      </form>
    </section>
  );
}
