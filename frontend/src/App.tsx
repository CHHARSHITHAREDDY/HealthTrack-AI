import { useEffect, useState } from "react";
import { Header } from "./components/Header";
import { ResultsDisplay } from "./components/ResultsDisplay";
import { SavedAssessments } from "./components/SavedAssessments";
import { SymptomInputForm } from "./components/SymptomInputForm";
import {
  ApiError,
  PREDICTION_UNAVAILABLE_ERROR,
  fetchSymptomCatalog,
  predictConditions,
} from "./services/api";
import {
  deleteSavedAssessment,
  exportAssessmentAsJson,
  loadSavedAssessments,
  saveAssessment,
} from "./services/storage";
import type { PredictResponse, SavedAssessment } from "./types/health";

type ViewState = "form" | "results" | "saved";

export function App() {
  const [view, setView] = useState<ViewState>("form");
  const [suggestedSymptoms, setSuggestedSymptoms] = useState<string[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [serverError, setServerError] = useState<string | null>(null);
  const [currentResult, setCurrentResult] = useState<PredictResponse | null>(
    null
  );
  const [savedItems, setSavedItems] = useState<SavedAssessment[]>(() =>
    loadSavedAssessments()
  );

  useEffect(() => {
    let cancelled = false;
    fetchSymptomCatalog()
      .then((data) => {
        if (!cancelled && Array.isArray(data.symptoms)) {
          setSuggestedSymptoms(data.symptoms);
        }
      })
      .catch(() => {
        // SymptomInputForm falls back gracefully to built-in suggestions
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const onPopState = () => {
      const path = window.location.pathname;
      if (path === "/results" && currentResult) {
        setView("results");
      } else if (path === "/saved") {
        setView("saved");
      } else {
        setView("form");
      }
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [currentResult]);

  const navigateTo = (nextView: ViewState) => {
    setView(nextView);
    const targetPath =
      nextView === "results"
        ? "/results"
        : nextView === "saved"
          ? "/saved"
          : "/";
    if (window.location.pathname !== targetPath) {
      window.history.pushState({}, "", targetPath);
    }
  };

  const handlePredict = async (symptoms: string[], topK: number) => {
    setIsLoading(true);
    setServerError(null);

    try {
      const result = await predictConditions(symptoms, topK);
      setCurrentResult(result);
      navigateTo("results");
    } catch (err) {
      if (err instanceof ApiError) {
        setServerError(err.message);
      } else {
        setServerError(PREDICTION_UNAVAILABLE_ERROR);
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleSaveResult = (result: PredictResponse) => {
    const saved = saveAssessment(result);
    setSavedItems((prev) => [saved, ...prev]);
  };

  const handleDeleteSaved = (id: string) => {
    setSavedItems(deleteSavedAssessment(id));
  };

  const handleOpenSaved = (result: PredictResponse) => {
    setCurrentResult(result);
    navigateTo("results");
  };

  return (
    <div className="app-shell">
      <Header
        savedCount={savedItems.length}
        activeView={view}
        onNavigateHome={() => navigateTo("form")}
        onNavigateSaved={() => navigateTo("saved")}
      />

      <main className="container main-content">
        {view === "form" && (
          <SymptomInputForm
            suggestedSymptoms={suggestedSymptoms}
            isLoading={isLoading}
            serverError={serverError}
            onClearServerError={() => setServerError(null)}
            onSubmit={handlePredict}
          />
        )}

        {view === "results" && currentResult && (
          <ResultsDisplay
            result={currentResult}
            onBack={() => navigateTo("form")}
            onSave={handleSaveResult}
            onExportJson={exportAssessmentAsJson}
          />
        )}

        {view === "saved" && (
          <SavedAssessments
            items={savedItems}
            onBack={() => navigateTo("form")}
            onOpen={handleOpenSaved}
            onDelete={handleDeleteSaved}
            onExportJson={exportAssessmentAsJson}
          />
        )}
      </main>

      <footer className="app-footer no-print">
        <div className="container footer-inner">
          <span>HealthTrack AI — Patient Symptom Pre-Visit Assistant</span>
          <span>
            Educational ML prototype using synthetic data. Not a substitute for
            professional medical care.
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
