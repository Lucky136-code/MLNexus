export type TaskType =
  | "auto"
  | "binary_classification"
  | "multiclass_classification"
  | "regression"
  | "clustering"
  | "anomaly_detection";

export type SelectionMode = "hybrid" | "intelligent" | "exhaustive";
export type OutlierStrategy = "none" | "clip_iqr" | "remove_iqr";
export type ScalerType = "auto" | "standard" | "robust" | "minmax";

export interface ColumnProfile {
  name: string;
  inferred_type: "numeric" | "categorical" | "datetime" | "text" | "id" | "constant";
  pandas_dtype: string;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  cardinality_ratio: number;
  outlier_count: number;
  outlier_pct: number;
  skewness: number | null;
  sample_values: unknown[];
  flags: string[];
}

export interface QualityReport {
  score: number;
  grade: string;
  missing_pct: number;
  duplicate_rows: number;
  duplicate_pct: number;
  outlier_pct: number;
  constant_columns: string[];
  id_columns: string[];
  datetime_columns: string[];
  high_cardinality_columns: string[];
  leakage_warnings: string[];
  imbalance_warning: string | null;
  recommended_task: string;
  recommended_target: string | null;
}

export interface DatasetProfilePayload {
  columns: ColumnProfile[];
  quality_report: QualityReport;
  correlations: {
    columns?: string[];
    values?: number[][];
  };
  suggested_cleaning: CleaningPlanRequest;
}

export interface CleaningPlanRequest {
  drop_duplicates: boolean;
  drop_constant_columns: boolean;
  drop_columns: string[];
  coerce_numeric_strings: boolean;
  outlier_strategy: OutlierStrategy;
  impute_strategy: "none" | "preview_only";
}

export interface CleaningActionItem {
  action: string;
  target: string;
  detail: string;
}

export interface CleaningResponse {
  cleaning_run_id: string;
  dataset_id: string;
  rows_before: number;
  rows_after: number;
  cols_before: number;
  cols_after: number;
  quality_score_after: number;
  actions_applied: CleaningActionItem[];
  profile: DatasetProfilePayload;
}

export interface DatasetUploadResponse {
  id: string;
  filename: string;
  n_rows: number;
  n_cols: number;
  quality_score: number;
  preview: Record<string, unknown>[];
  profile: DatasetProfilePayload;
  suggested_cleaning: CleaningPlanRequest;
  created_at: string;
}

export interface DatasetSummary {
  id: string;
  filename: string;
  n_rows: number;
  n_cols: number;
  quality_score: number;
  has_cleaned_version: boolean;
  created_at: string;
}

export interface ExperimentRunRequest {
  dataset_id: string;
  use_cleaned: boolean;
  target_col: string | null;
  task_type: TaskType;
  optimization_metric: string | null;
  selection_mode: SelectionMode;
  test_size: number;
  cv_folds: number;
  enable_tuning: boolean;
  tuning_trials: number;
  top_k_to_tune: number;
  exclude_columns: string[];
  use_polynomial_features: boolean;
  handle_imbalance: boolean;
  scaler_type: ScalerType;
  clip_outliers?: boolean | null;
}

export interface ExperimentLaunchResponse {
  experiment_id: string;
  status: string;
  task_type: string;
  optimization_metric: string;
  message: string;
}

export interface ExperimentStatusResponse {
  experiment_id: string;
  dataset_id: string;
  status: "pending" | "running" | "completed" | "failed";
  progress: number;
  current_stage: string;
  task_type: string;
  optimization_metric: string;
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface ModelRunSummary {
  id: string;
  model_name: string;
  family: string;
  primary_score: number;
  metrics: Record<string, number | null>;
  cv_scores: { mean: number; std: number; folds: number[] } | null;
  best_params: Record<string, unknown> | null;
  train_time_sec: number;
  is_winner: boolean;
  tuned: boolean;
}

export interface ExperimentResultsResponse {
  experiment_id: string;
  dataset_id: string;
  target_col: string | null;
  task_type: string;
  optimization_metric: string;
  status: string;
  selection_reasoning: {
    mode?: string;
    meta_features?: Record<string, unknown>;
    selected?: { name: string; reason: string }[];
    skipped?: { name: string; reason: string }[];
  };
  winner: ModelRunSummary | null;
  leaderboard: ModelRunSummary[];
  explainability: {
    method?: string;
    top_features?: { feature: string; importance: number }[];
    note?: string;
  } | null;
  diagnostics: {
    confusion_matrix?: number[][];
    actual_sample?: number[];
    predicted_sample?: number[];
    residuals_sample?: number[];
    pca_2d?: number[][];
    labels_sample?: number[];
  } | null;
  summary: {
    n_train?: number;
    n_test?: number;
    n_features_raw?: number;
    feature_columns?: string[];
    class_names?: string[];
    failed_models?: { model_name: string; error: string }[];
  } | null;
}

export interface SinglePredictionResponse {
  run_id: string;
  model_name: string;
  task_type: string;
  prediction: string | number;
  probabilities: Record<string, number> | null;
  local_explanation: { feature: string; contribution: number }[] | null;
}

export interface BatchPredictionResponse {
  run_id: string;
  model_name: string;
  task_type: string;
  n_rows: number;
  predictions: (string | number)[];
  probabilities: Record<string, number>[] | null;
}
