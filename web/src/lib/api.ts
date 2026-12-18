export const API_URL = (
  (import.meta.env.VITE_API_URL as string | undefined) ?? "http://127.0.0.1:8000"
).replace(/\/$/, "");

export type RiskLevel = "Low" | "Medium" | "High";

export interface FeatureContribution {
  feature: string;
  direction: "Raises fraud risk" | "Lowers fraud risk";
  contribution: number;
  impact: number;
}

export interface Prediction {
  base_fraud_probability: number;
  fraud_probability: number;
  prediction: "Fraud" | "Legitimate";
  risk_level: RiskLevel;
  rule_signals: string[];
  top_features: FeatureContribution[] | null;
}

export interface Health {
  status: string;
  model_loaded: boolean;
  model_type: string;
}

/** The claim body accepted by POST /predict. */
export interface ClaimPayload {
  months_as_customer: number;
  age: number;
  policy_bind_date: string;
  policy_state: string;
  policy_csl: string;
  policy_deductable: number;
  policy_annual_premium: number;
  insured_sex: string;
  insured_education_level: string;
  insured_occupation: string;
  insured_relationship: string;
  incident_date: string;
  incident_type: string;
  collision_type: string;
  incident_severity: string;
  authorities_contacted: string;
  incident_state: string;
  incident_city: string;
  incident_hour_of_the_day: number;
  number_of_vehicles_involved: number;
  property_damage: string;
  bodily_injuries: number;
  witnesses: number;
  police_report_available: string;
  auto_year: number;
  total_claim_amount: number;
  injury_claim: number;
  property_claim: number;
  vehicle_claim: number;
}

async function readError(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (Array.isArray(body?.detail)) {
      return body.detail.map((item: { msg: string }) => item.msg).join("; ");
    }
    return body?.detail ?? `HTTP ${response.status}`;
  } catch {
    return `HTTP ${response.status}`;
  }
}

export async function fetchHealth(): Promise<Health> {
  const response = await fetch(`${API_URL}/health`);
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}

export interface BatchPrediction {
  total: number;
  high_risk: number;
  medium_risk: number;
  low_risk: number;
  predictions: Prediction[];
}

/** The API accepts at most 500 claims per call. */
const BATCH_CHUNK = 500;

export async function fetchBatchPredictions(
  claims: ClaimPayload[],
  onProgress?: (done: number, total: number) => void,
): Promise<BatchPrediction> {
  const merged: BatchPrediction = {
    total: 0,
    high_risk: 0,
    medium_risk: 0,
    low_risk: 0,
    predictions: [],
  };

  for (let start = 0; start < claims.length; start += BATCH_CHUNK) {
    const chunk = claims.slice(start, start + BATCH_CHUNK);
    const response = await fetch(`${API_URL}/predict/batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ claims: chunk }),
    });
    if (!response.ok) throw new Error(await readError(response));

    const part: BatchPrediction = await response.json();
    merged.total += part.total;
    merged.high_risk += part.high_risk;
    merged.medium_risk += part.medium_risk;
    merged.low_risk += part.low_risk;
    merged.predictions.push(...part.predictions);
    onProgress?.(Math.min(start + BATCH_CHUNK, claims.length), claims.length);
  }

  return merged;
}

/** POST /report and return the file as a blob. */
export async function fetchReport(claim: ClaimPayload, format: "html" | "pdf"): Promise<Blob> {
  const params = new URLSearchParams({ format, explanation_limit: "12" });
  const response = await fetch(`${API_URL}/report?${params}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(claim),
  });
  if (!response.ok) throw new Error(await readError(response));
  return response.blob();
}

/** Hand a generated file to the browser as a download. */
export function saveBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function fetchPrediction(
  claim: ClaimPayload,
  explanationLimit = 12,
): Promise<Prediction> {
  const params = new URLSearchParams({
    include_explanation: "true",
    explanation_limit: String(explanationLimit),
  });
  const response = await fetch(`${API_URL}/predict?${params}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(claim),
  });
  if (!response.ok) throw new Error(await readError(response));
  return response.json();
}
