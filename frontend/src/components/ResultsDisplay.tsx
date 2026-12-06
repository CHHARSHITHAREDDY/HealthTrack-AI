import { useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  Bookmark,
  Check,
  Download,
  Printer,
  ShieldAlert,
} from "lucide-react";
import type { PredictResponse } from "../types/health";

interface ResultsDisplayProps {
  result: PredictResponse;
  onBack: () => void;
  onSave: (result: PredictResponse) => void;
  onExportJson: (result: PredictResponse) => void;
}

export function ResultsDisplay({
  result,
  onBack,
  onSave,
  onExportJson,
}: ResultsDisplayProps) {
  const [hasSaved, setHasSaved] = useState(false);

  const handleSaveClick = () => {
    onSave(result);
    setHasSaved(true);
  };

  return (
    <section className="results-page" aria-labelledby="results-heading">
      <div className="results-toolbar no-print">
        <button type="button" className="btn btn-ghost" onClick={onBack}>
          <ArrowLeft size={16} aria-hidden="true" />
          Check New Symptoms
        </button>

        <div className="toolbar-actions">
          <button
            type="button"
            className={`btn ${hasSaved ? "btn-success" : "btn-secondary"}`}
            onClick={handleSaveClick}
            disabled={hasSaved}
          >
            {hasSaved ? (
              <>
                <Check size={16} aria-hidden="true" />
                Saved to Assessments
              </>
            ) : (
              <>
                <Bookmark size={16} aria-hidden="true" />
                Save Results
              </>
            )}
          </button>

          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => onExportJson(result)}
          >
            <Download size={16} aria-hidden="true" />
            Export JSON
          </button>

          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => window.print()}
          >
            <Printer size={16} aria-hidden="true" />
            Print
          </button>
        </div>
      </div>

      {result.emergency && (
        <div
          className="alert-banner alert-emergency"
          role="alert"
          aria-live="assertive"
        >
          <AlertTriangle size={22} aria-hidden="true" />
          <div>
            <strong>Seek urgent medical care / call emergency services</strong>
            <p>
              {result.emergency_message ||
                "Your symptoms include emergency warning signs. Please seek immediate medical attention."}
            </p>
          </div>
        </div>
      )}

      <div className="card results-summary-card">
        <div className="summary-header">
          <div>
            <span className="eyebrow">Assessment Summary</span>
            <h1 id="results-heading">Potential Health Conditions</h1>
          </div>
          <span className="model-pill">
            Model: {result.model_name.replace(/_/g, " ")}
          </span>
        </div>

        <div className="summary-meta">
          <div>
            <span className="section-caption">Entered symptoms</span>
            <div className="chip-list">
              {result.input_symptoms.map((symptom) => (
                <span key={symptom} className="chip chip-neutral">
                  {symptom}
                </span>
              ))}
            </div>
          </div>

          {result.matched_terms.length > 0 && (
            <div>
              <span className="section-caption">Matched model signals</span>
              <p className="matched-terms-text">
                {result.matched_terms.join(" · ")}
              </p>
            </div>
          )}
        </div>
      </div>

      <div className="predictions-grid" aria-label="Predicted conditions">
        {result.predictions.map((item, index) => (
          <article key={item.condition} className="card prediction-card">
            <div className="prediction-top">
              <div className="prediction-title-group">
                <span className="rank-badge">#{index + 1}</span>
                <div>
                  <h2>{item.condition}</h2>
                  <span
                    className={`urgency-badge urgency-${item.urgency.toLowerCase()}`}
                  >
                    {item.urgency} Urgency
                  </span>
                </div>
              </div>

              <div className="confidence-stat">
                <span className="confidence-value">
                  {item.confidence_percent.toFixed(1)}%
                </span>
                <span className="confidence-label">confidence</span>
              </div>
            </div>

            <div
              className="confidence-bar-track"
              role="progressbar"
              aria-valuenow={Math.round(item.confidence_percent)}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-label={`${item.condition} confidence ${item.confidence_percent.toFixed(1)} percent`}
            >
              <div
                className="confidence-bar-fill"
                style={{ width: `${Math.max(4, item.confidence_percent)}%` }}
              />
            </div>

            <p className="condition-description">{item.description}</p>

            <div className="guidance-box">
              <strong>Suggested next step:</strong> {item.guidance}
            </div>

            {item.common_symptoms.length > 0 && (
              <div className="typical-symptoms">
                <span className="section-caption">Commonly associated with</span>
                <div className="chip-list">
                  {item.common_symptoms.map((sym) => (
                    <span key={sym} className="chip chip-subtle">
                      {sym}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </article>
        ))}
      </div>

      <aside className="alert-banner alert-disclaimer" aria-label="Medical disclaimer">
        <ShieldAlert size={20} aria-hidden="true" />
        <p>{result.disclaimer}</p>
      </aside>
    </section>
  );
}
