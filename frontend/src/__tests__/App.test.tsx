import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import {
  EMPTY_SYMPTOM_ERROR,
  PREDICTION_UNAVAILABLE_ERROR,
} from "../services/api";

const MOCK_CATALOG = {
  symptoms: ["fever", "cough", "sore throat", "headache", "chills"],
  conditions: [],
  model: { name: "logistic_regression" },
};

const MOCK_PREDICTIONS = {
  input_symptoms: ["fever", "chills"],
  matched_terms: ["chills", "fever"],
  model_name: "logistic_regression",
  disclaimer: "Informational only — consult a healthcare provider.",
  predictions: [
    {
      condition: "Influenza (Flu)",
      confidence: 0.72,
      confidence_percent: 72.0,
      description: "Viral respiratory illness.",
      guidance: "Rest and stay hydrated.",
      urgency: "Moderate",
      common_symptoms: ["high fever", "chills"],
    },
    {
      condition: "Common Cold",
      confidence: 0.14,
      confidence_percent: 14.0,
      description: "Mild upper respiratory infection.",
      guidance: "Rest and fluids.",
      urgency: "Low",
      common_symptoms: ["runny nose", "sore throat"],
    },
    {
      condition: "Acute Bronchitis",
      confidence: 0.08,
      confidence_percent: 8.0,
      description: "Inflammation of the bronchial tubes.",
      guidance: "Monitor breathing.",
      urgency: "Moderate",
      common_symptoms: ["persistent cough"],
    },
  ],
};

describe("HealthTrack AI App", () => {
  beforeEach(() => {
    window.localStorage.clear();
    window.history.pushState({}, "", "/");
    vi.restoreAllMocks();
  });

  it("displays validation error when submitting without entering symptoms", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify(MOCK_CATALOG), { status: 200 })
    );

    render(<App />);
    const user = userEvent.setup();

    await user.click(screen.getByRole("button", { name: /analyze symptoms/i }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(EMPTY_SYMPTOM_ERROR);
  });

  it("submits symptoms, displays at least 3 conditions with confidence, and allows saving", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify(MOCK_CATALOG), { status: 200 })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(MOCK_PREDICTIONS), { status: 200 })
      );

    render(<App />);
    const user = userEvent.setup();

    const input = screen.getByLabelText(/describe or add your symptoms/i);
    await user.type(input, "fever, chills");
    await user.click(screen.getByRole("button", { name: /analyze symptoms/i }));

    await waitFor(() => {
      expect(
        screen.getByRole("heading", { name: /potential health conditions/i })
      ).toBeInTheDocument();
    });

    expect(screen.getByText("Influenza (Flu)")).toBeInTheDocument();
    expect(screen.getByText("72.0%")).toBeInTheDocument();
    expect(screen.getByText("Common Cold")).toBeInTheDocument();
    expect(screen.getByText("14.0%")).toBeInTheDocument();
    expect(screen.getByText("Acute Bronchitis")).toBeInTheDocument();
    expect(screen.getByText("8.0%")).toBeInTheDocument();

    const saveButton = screen.getByRole("button", { name: /save results/i });
    await user.click(saveButton);
    expect(
      screen.getByRole("button", { name: /saved to assessments/i })
    ).toBeDisabled();

    // Navigate to Saved Results view
    await user.click(screen.getByRole("button", { name: /saved results/i }));
    expect(
      screen.getByRole("heading", { name: /saved symptom assessments/i })
    ).toBeInTheDocument();
    expect(screen.getByText(/top match: influenza/i)).toBeInTheDocument();

    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("displays graceful error when the model cannot make predictions", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify(MOCK_CATALOG), { status: 200 })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: PREDICTION_UNAVAILABLE_ERROR }), {
          status: 422,
        })
      );

    render(<App />);
    const user = userEvent.setup();

    const input = screen.getByLabelText(/describe or add your symptoms/i);
    await user.type(input, "asdfghjkl");
    await user.click(screen.getByRole("button", { name: /analyze symptoms/i }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(PREDICTION_UNAVAILABLE_ERROR);
  });

  it("displays urgent care banner above results for emergency red-flag symptoms", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify(MOCK_CATALOG), { status: 200 })
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            ...MOCK_PREDICTIONS,
            input_symptoms: ["chest pain", "shortness of breath"],
            emergency: true,
            emergency_symptoms: ["chest pain", "shortness of breath"],
            emergency_message:
              "Seek urgent medical care / call emergency services immediately if you are experiencing these warning symptoms.",
          }),
          { status: 200 }
        )
      );

    render(<App />);
    const user = userEvent.setup();

    const input = screen.getByLabelText(/describe or add your symptoms/i);
    await user.type(input, "chest pain, shortness of breath");
    await user.click(screen.getByRole("button", { name: /analyze symptoms/i }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(
      /seek urgent medical care \/ call emergency services/i
    );
    expect(screen.getByText("Influenza (Flu)")).toBeInTheDocument();
    expect(screen.getByText("Common Cold")).toBeInTheDocument();
    expect(screen.getByText("Acute Bronchitis")).toBeInTheDocument();
  });
});
