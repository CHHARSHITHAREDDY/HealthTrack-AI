export interface ConditionPrediction {
  condition: string;
  confidence: number;
  confidence_percent: number;
  description: string;
  guidance: string;
  urgency: string;
  common_symptoms: string[];
}

export interface PredictResponse {
  input_symptoms: string[];
  matched_terms: string[];
  predictions: ConditionPrediction[];
  model_name: string;
  disclaimer: string;
  emergency?: boolean;
  emergency_symptoms?: string[];
  emergency_message?: string | null;
}

export interface SymptomCatalogResponse {
  symptoms: string[];
  conditions: Array<{
    name: string;
    description: string;
    guidance: string;
    urgency: string;
    common_symptoms: string[];
  }>;
  model: {
    name: string;
    dataset_size?: number;
    test_metrics?: {
      accuracy: number;
      macro_f1: number;
      top_3_accuracy: number;
    };
  };
}

export interface SavedAssessment {
  id: string;
  savedAt: string;
  result: PredictResponse;
}
