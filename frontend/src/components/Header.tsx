import { Activity, Bookmark } from "lucide-react";

interface HeaderProps {
  savedCount: number;
  activeView: "form" | "results" | "saved";
  onNavigateHome: () => void;
  onNavigateSaved: () => void;
}

export function Header({
  savedCount,
  activeView,
  onNavigateHome,
  onNavigateSaved,
}: HeaderProps) {
  return (
    <header className="app-header">
      <div className="container header-inner">
        <button
          type="button"
          className="brand-button"
          onClick={onNavigateHome}
          aria-label="HealthTrack AI Home"
        >
          <span className="brand-mark" aria-hidden="true">
            <Activity size={20} strokeWidth={2.4} />
          </span>
          <span className="brand-text">
            <strong>HealthTrack AI</strong>
            <span className="brand-subtitle">Patient Symptom Insights</span>
          </span>
        </button>

        <nav className="header-nav" aria-label="Primary navigation">
          <button
            type="button"
            className={`nav-pill ${activeView === "form" ? "active" : ""}`}
            onClick={onNavigateHome}
          >
            Symptom Checker
          </button>
          <button
            type="button"
            className={`nav-pill ${activeView === "saved" ? "active" : ""}`}
            onClick={onNavigateSaved}
          >
            <Bookmark size={15} aria-hidden="true" />
            <span>Saved Results</span>
            {savedCount > 0 && (
              <span className="badge-count" aria-label={`${savedCount} saved`}>
                {savedCount}
              </span>
            )}
          </button>
        </nav>
      </div>
    </header>
  );
}
