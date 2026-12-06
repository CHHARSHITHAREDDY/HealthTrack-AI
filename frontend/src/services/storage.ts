import type { PredictResponse, SavedAssessment } from "../types/health";

const STORAGE_KEY = "healthtrack_saved_assessments_v1";

export function loadSavedAssessments(): SavedAssessment[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as SavedAssessment[]) : [];
  } catch {
    return [];
  }
}

export function saveAssessment(result: PredictResponse): SavedAssessment {
  const entry: SavedAssessment = {
    id:
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `assessment-${Date.now()}`,
    savedAt: new Date().toISOString(),
    result,
  };

  const existing = loadSavedAssessments();
  const updated = [entry, ...existing].slice(0, 20);
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // Ignore storage quota errors cleanly
  }
  return entry;
}

export function deleteSavedAssessment(id: string): SavedAssessment[] {
  const updated = loadSavedAssessments().filter((item) => item.id !== id);
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // Ignore storage errors cleanly
  }
  return updated;
}

export function exportAssessmentAsJson(result: PredictResponse): void {
  const payload = {
    generated_by: "HealthTrack AI",
    exported_at: new Date().toISOString(),
    ...result,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `healthtrack-results-${new Date().toISOString().slice(0, 10)}.json`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
