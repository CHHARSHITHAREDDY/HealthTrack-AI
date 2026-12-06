import type { PredictResponse, SymptomCatalogResponse } from "../types/health";

export const EMPTY_SYMPTOM_ERROR = "Please enter at least one symptom";
export const PREDICTION_UNAVAILABLE_ERROR =
  "Unable to predict conditions at this time";

const API_BASE = import.meta.env.VITE_API_URL ?? "";

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export async function fetchSymptomCatalog(): Promise<SymptomCatalogResponse> {
  const response = await fetch(`${API_BASE}/api/symptoms`);
  if (!response.ok) {
    throw new ApiError("Unable to load symptom suggestions", response.status);
  }
  return (await response.json()) as SymptomCatalogResponse;
}

export async function predictConditions(
  symptoms: string[],
  topK = 3
): Promise<PredictResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ symptoms, top_k: topK }),
    });
  } catch {
    throw new ApiError(PREDICTION_UNAVAILABLE_ERROR, 503);
  }

  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    throw new ApiError(PREDICTION_UNAVAILABLE_ERROR, response.status);
  }

  if (!response.ok) {
    const detail =
      typeof payload === "object" &&
      payload !== null &&
      "detail" in payload &&
      typeof (payload as { detail?: unknown }).detail === "string"
        ? (payload as { detail: string }).detail
        : PREDICTION_UNAVAILABLE_ERROR;
    throw new ApiError(detail || PREDICTION_UNAVAILABLE_ERROR, response.status);
  }

  const result = payload as PredictResponse;
  if (!result.predictions || result.predictions.length === 0) {
    throw new ApiError(PREDICTION_UNAVAILABLE_ERROR, 422);
  }

  return result;
}
