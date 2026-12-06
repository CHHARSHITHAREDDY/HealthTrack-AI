import { ArrowLeft, Calendar, Download, Trash2 } from "lucide-react";
import type { PredictResponse, SavedAssessment } from "../types/health";

interface SavedAssessmentsProps {
  items: SavedAssessment[];
  onBack: () => void;
  onOpen: (result: PredictResponse) => void;
  onDelete: (id: string) => void;
  onExportJson: (result: PredictResponse) => void;
}

export function SavedAssessments({
  items,
  onBack,
  onOpen,
  onDelete,
  onExportJson,
}: SavedAssessmentsProps) {
  return (
    <section className="saved-page" aria-labelledby="saved-heading">
      <div className="results-toolbar">
        <button type="button" className="btn btn-ghost" onClick={onBack}>
          <ArrowLeft size={16} aria-hidden="true" />
          Back to Symptom Checker
        </button>
      </div>

      <div className="card">
        <h1 id="saved-heading">Saved Symptom Assessments</h1>
        <p className="lead-copy">
          Reports you save stay stored locally in your browser so you can review
          or export them before your appointment.
        </p>

        {items.length === 0 ? (
          <div className="empty-state">
            <p>You have not saved any symptom assessments yet.</p>
            <button type="button" className="btn btn-primary" onClick={onBack}>
              Start a Symptom Check
            </button>
          </div>
        ) : (
          <div className="saved-list">
            {items.map((entry) => {
              const topPrediction = entry.result.predictions[0];
              return (
                <article key={entry.id} className="saved-item">
                  <div className="saved-item-main">
                    <div className="saved-date">
                      <Calendar size={14} aria-hidden="true" />
                      <time dateTime={entry.savedAt}>
                        {new Date(entry.savedAt).toLocaleString()}
                      </time>
                    </div>
                    <h2>
                      Top match: {topPrediction?.condition} (
                      {topPrediction?.confidence_percent.toFixed(1)}%)
                    </h2>
                    <p className="saved-symptoms">
                      Symptoms: {entry.result.input_symptoms.join(", ")}
                    </p>
                  </div>

                  <div className="saved-item-actions">
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={() => onOpen(entry.result)}
                    >
                      View Report
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost"
                      onClick={() => onExportJson(entry.result)}
                      aria-label="Export saved report as JSON"
                    >
                      <Download size={16} aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-danger-text"
                      onClick={() => onDelete(entry.id)}
                      aria-label="Delete saved assessment"
                    >
                      <Trash2 size={16} aria-hidden="true" />
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
