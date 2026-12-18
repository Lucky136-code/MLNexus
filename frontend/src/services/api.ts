import type {
  BatchPredictionResponse,
  CleaningPlanRequest,
  CleaningResponse,
  DatasetProfilePayload,
  DatasetSummary,
  DatasetUploadResponse,
  ExperimentLaunchResponse,
  ExperimentResultsResponse,
  ExperimentRunRequest,
  ExperimentStatusResponse,
  SinglePredictionResponse,
} from "../types/automl";

const STORAGE_KEY = "mlnexus_api_base";

function normalizeBase(raw: string | null | undefined): string {
  return (raw ?? "").trim().replace(/\/+$/, "");
}

export function getApiBase(): string {
  if (typeof window !== "undefined") {
    const params = new URLSearchParams(window.location.search);
    const paramApi = params.get("api");
    if (paramApi !== null) {
      if (paramApi === "reset" || paramApi === "") {
        window.localStorage.removeItem(STORAGE_KEY);
      } else {
        const cleaned = normalizeBase(paramApi);
        window.localStorage.setItem(STORAGE_KEY, cleaned);
        return cleaned;
      }
    }
    const stored = normalizeBase(window.localStorage.getItem(STORAGE_KEY));
    if (stored) return stored;
  }
  return normalizeBase(import.meta.env.VITE_API_BASE);
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const base = getApiBase();
  const headers = new Headers(init?.headers);
  if (base.includes("ngrok")) {
    headers.set("ngrok-skip-browser-warning", "true");
  }
  const res = await fetch(`${base}${url}`, { ...init, headers });
  if (!res.ok) {
    let detail =
      res.status === 404 && !base
        ? "Backend API unavailable. Pass ?api=https://<tunnel-url> or set VITE_API_BASE."
        : `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) {
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => requestJson<{ status: string; service: string; version: string }>("/health"),

  listDatasets: () => requestJson<DatasetSummary[]>("/api/v1/datasets"),

  uploadDataset: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return requestJson<DatasetUploadResponse>("/api/v1/datasets/upload", {
      method: "POST",
      body: form,
    });
  },

  getDatasetProfile: (datasetId: string, useCleaned = false) =>
    requestJson<{
      id: string;
      filename: string;
      n_rows: number;
      n_cols: number;
      quality_score: number;
      has_cleaned_version: boolean;
      preview: Record<string, unknown>[];
      profile: DatasetProfilePayload;
    }>(`/api/v1/datasets/${datasetId}/profile?use_cleaned=${useCleaned}`),

  cleanDataset: (datasetId: string, plan: CleaningPlanRequest) =>
    requestJson<CleaningResponse>(`/api/v1/datasets/${datasetId}/clean`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(plan),
    }),

  runExperiment: (payload: ExperimentRunRequest) =>
    requestJson<ExperimentLaunchResponse>("/api/v1/experiments/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  listExperiments: (datasetId?: string) =>
    requestJson<ExperimentStatusResponse[]>(
      datasetId ? `/api/v1/experiments?dataset_id=${encodeURIComponent(datasetId)}` : "/api/v1/experiments"
    ),

  getExperimentStatus: (experimentId: string) =>
    requestJson<ExperimentStatusResponse>(`/api/v1/experiments/${experimentId}/status`),

  getExperimentResults: (experimentId: string) =>
    requestJson<ExperimentResultsResponse>(`/api/v1/experiments/${experimentId}/results`),

  predictSingle: (runId: string, features: Record<string, unknown>, includeExplanation = true) =>
    requestJson<SinglePredictionResponse>(`/api/v1/models/${runId}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features, include_explanation: includeExplanation }),
    }),

  predictBatch: (runId: string, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return requestJson<BatchPredictionResponse>(`/api/v1/models/${runId}/predict-batch`, {
      method: "POST",
      body: form,
    });
  },

  modelDownloadUrl: (runId: string) => `${getApiBase()}/api/v1/models/${runId}/download`,
};
