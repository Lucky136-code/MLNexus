# MLNexus (AutoML Studio) — Minor Project Documentation

> **Document Purpose:** Complete technical and academic specification for the **MLNexus (AutoML Studio)** minor project, covering the problem statement, dataset and machine learning challenges, proposed solutions, technology stack, planned folder/file architecture, and end-to-end system workflow.

---

## 1. Executive Summary — What We Are Building

**MLNexus (AutoML Studio)** is a modular, full-stack **Automated Machine Learning (AutoML) Platform** with a dedicated **FastAPI REST backend**, structured **`database/` persistence layer**, and a decoupled **frontend web interface** (built in Phase 2 after the backend is complete).

Unlike basic scripts that blindly run default models on a clean CSV, MLNexus is designed as an **end-to-end intelligent ML pipeline** that accepts raw, imperfect tabular datasets and automates:

1. **Data Profiling & Quality Scoring (0–100)** — Inspects schema, missingness, duplicates, outliers, cardinality, leakage risk, and class imbalance before touching any data.
2. **Transparent, Reversible Data Cleaning** — Selects appropriate imputation, outlier handling, deduplication, and encoding strategies with human-in-the-loop review.
3. **Automated Feature Engineering** — Extracts datetime features, applies model-appropriate scaling/encoding, and removes redundant or zero-variance columns.
4. **Automatic Task Detection** — Identifies whether a problem is **Binary Classification**, **Multiclass Classification**, **Regression**, **Clustering**, or **Anomaly Detection** (with manual override).
5. **Intelligent Algorithm Selection** — Uses dataset meta-features (sample size, dimensionality, categorical ratio, imbalance, linearity) to shortlist suitable algorithms instead of brute-forcing everything blindly.
6. **Leakage-Free Model Training & Optimization** — Executes split-first pipelines (`ColumnTransformer` / `Pipeline` fitted strictly on training folds), cross-validation, and budget-controlled hyperparameter optimization.
7. **Multi-Metric Evaluation & Explainability (XAI)** — Ranks models using task-appropriate metrics and generates feature importance, local/global explanations (SHAP/permutation), confusion matrices, and residual diagnostics.
8. **Model Export & Prediction API** — Packages the entire fitted preprocessing + model pipeline as a versioned artifact and exposes live single-record and batch prediction endpoints.

---

## 2. Current Problems & How We Solve Them

### 2.1 Problems with Raw Real-World Datasets

| Problem | Why It Breaks Standard ML Scripts | How MLNexus Solves It |
|---|---|---|
| **Inconsistent File Formats & Encodings** | Files arrive as `.csv`, `.tsv`, or `.xlsx` with UTF-8 BOM, `latin1`/`cp1252` encodings, extra whitespace, or mixed delimiters, causing parser crashes. | Multi-encoding, multi-delimiter ingestion engine with schema normalization and explicit validation errors. |
| **Mixed / Polluted Column Types** | Numeric columns contain currency symbols, commas (`"1,200"`), or strings (`"N/A"`, `"unknown"`), forcing pandas to treat numbers as text. | Type coercion & dirty-token sanitization during profiling, reporting converted vs. unparseable values. |
| **Missing Values** | Simply dropping rows loses data; naive mean imputation distorts skewed features or leaks test statistics. | Column-aware imputation (median/mean/KNN for numeric, mode/constant for categorical) plus missingness-indicator flags, fitted inside CV folds. |
| **Duplicate Records & Constant Columns** | Exact duplicates bias evaluation (especially if the same row lands in both train and test); zero-variance columns waste compute. | Automatic duplicate detection/removal before splitting and automatic variance-threshold pruning. |
| **Identifier (ID) & Leakage Columns** | Columns like `user_id`, `uuid`, or post-outcome proxies give artificially high accuracy during training but fail completely in production. | Heuristic ID detection (uniqueness + name patterns) and target-correlation/leakage warnings flagged for exclusion. |
| **Outliers & Skewed Distributions** | Extreme values break linear models, SVMs, k-NN, and neural networks. | Skewness & IQR/Z-score diagnostics with automatic `RobustScaler` or quantile/IQR capping options. |
| **High-Cardinality & Unseen Categories** | One-hot encoding a column with 500+ categories explodes memory; new categories at test/inference time crash rigid encoders. | Frequency/target encoding for high-cardinality columns and `handle_unknown="ignore"` / `"use_encoded_value"` safeguards. |
| **Raw Datetime & Text Columns** | Models cannot compute math on `"2025-04-12"` strings. | Automatic extraction of calendar/cyclical features (`year`, `month`, `day`, `dayofweek`, elapsed deltas) or TF-IDF for text. |

### 2.2 Problems with Naive Machine Learning Pipelines

| Problem | Why It Happens in Simple Prototypes | How MLNexus Solves It |
|---|---|---|
| **Data Leakage (Silent Accuracy Inflation)** | Scaling, imputing, encoding, or oversampling (SMOTE) on the entire dataset *before* train/test splitting leaks test distribution into training. | **Strict Split-First Architecture:** Every transformation is wrapped inside a `scikit-learn` / `imblearn` `Pipeline` fitted *only* on `X_train` (and inside each CV fold). |
| **Misleading Accuracy on Imbalanced Data** | On a 95% / 5% fraud dataset, predicting all `0` gives 95% accuracy while catching 0 fraud cases. | Stratified splits, imbalance detection warnings, `class_weight="balanced"` / SMOTE inside folds, and ranking by F1, ROC-AUC, or PR-AUC. |
| **Blind Brute-Force Training** | Running slow kernel SVMs or large grids on 100k rows wastes compute; running incompatible models fails silently. | **Algorithm Registry + Selection Engine:** Filters algorithms by task type, dataset size, dimensionality, and feature types before training. |
| **Overfitting to Validation/Test Data** | Tuning hyperparameters directly on test performance compromises generalization. | Nested/CV-based hyperparameter tuning (`Optuna` / `GridSearchCV` / `HalvingRandomSearchCV`) on training folds only; test set is touched once for final evaluation. |
| **Inconsistent Preprocessing per Model Family** | Tree models work well unscaled, while Linear/SVM/k-NN/MLP require feature scaling. | Model-family-aware pipeline variants (scaled pipeline for linear/distance/neural models; clean encoded pipeline for tree models). |
| **Black-Box Results with Zero Trust** | A single accuracy number does not explain *why* a model made a prediction or whether it relies on spurious features. | Built-in **Explainability Engine** providing permutation importance, SHAP global/local explanations, confusion matrices, and residual plots. |
| **Train–Serving Skew** | Exporting only a model without its fitted imputer/scaler/encoder causes inference failures on raw inputs. | Exports a **self-contained pipeline bundle** + input schema metadata, served directly via FastAPI `/predict` endpoints. |

### 2.3 Engineering Problems Solved by Separating Backend, Frontend & Database

- **Monolithic UI Blocking:** In single-file Streamlit prototypes, long training jobs freeze the UI and lose state on refresh. Separating a **FastAPI backend** with background jobs keeps the UI responsive and persists state in `database/`.
- **No Experiment Memory:** Without a database, every run disappears when the browser closes. Using `database/` tracks datasets, cleaning logs, experiments, leaderboards, and model versions.
- **No API for External Apps:** A REST API lets both our frontend and external applications call `/predict` directly with automatic Swagger/OpenAPI docs.

---

## 3. Proposed Technology Stack

To keep the **Minor Project** realistic, fast to build, and professionally structured—while preserving clean upgrade paths for a Major Project or production deployment—the stack is organized into **Core Stack (Phase 1 & 2)** and **Optional Extensions**.

| Layer | Technology (Core Minor Project) | Purpose | Upgrade Path (Enterprise / Major) |
|---|---|---|---|
| **Backend API** | **Python 3.11+**, **FastAPI**, **Uvicorn**, **Pydantic v2** | Async REST API, request/response validation, auto Swagger UI (`/docs`) | Gunicorn + Uvicorn workers, JWT Auth |
| **Async Job Runner** | **FastAPI `BackgroundTasks`** + Thread/Process Pool | Non-blocking training & tuning jobs with status polling | Celery + Redis |
| **Metadata Database** | **SQLite** + **SQLAlchemy ORM** (`database/mlnexus.db`) | Stores dataset metadata, profiling reports, job status, experiment runs, model metrics | PostgreSQL |
| **Artifact & Data Storage** | **Local Filesystem** (`database/uploads/`, `cleaned/`, `artifacts/`, `reports/`) | Stores raw datasets, cleaned snapshots, serialized `.pkl`/`.joblib` pipelines, and JSON/HTML reports | MinIO / AWS S3 |
| **Data Processing** | **Pandas**, **NumPy**, **OpenPyXL** | CSV/TSV/Excel loading, profiling statistics, transformations | Polars / DuckDB for large datasets |
| **Core ML & Pipelines** | **Scikit-learn**, **Imbalanced-learn** (optional SMOTE) | Leakage-free `Pipeline` / `ColumnTransformer`, classification, regression, clustering, anomaly detection | PyTorch (deep learning / tabular) |
| **Gradient Boosting** | **XGBoost**, **LightGBM**, **CatBoost** | High-performance tabular boosting algorithms | Distributed training |
| **Hyperparameter Tuning** | **Optuna** (+ Scikit-learn `GridSearchCV` / `HalvingRandomSearchCV`) | Budget-aware Bayesian & successive-halving optimization | Multi-objective Pareto tuning |
| **Explainability (XAI)** | **SHAP**, **Scikit-learn `permutation_importance`** | Global feature importance & local prediction attribution | LIME, Partial Dependence Plots |
| **Visualization (Data/Plots)** | **Plotly** (JSON specs returned by API or rendered on frontend) | Interactive charts (leaderboards, confusion matrix, residuals, PCA clusters, SHAP) | — |
| **Frontend (Built After Backend)** | **Next.js (React) + Tailwind CSS** *(or React + Vite)* | Multi-stage dashboard, dataset inspection, job progress monitor, interactive charts | Role-based org workspaces |
| **Testing & Quality** | **Pytest**, **HTTPX** (FastAPI `TestClient`) | Unit tests for ML engine & integration tests for API endpoints | CI/CD + Docker |

---

## 4. Planned Repository Folder Structure

Each folder has a single, clear responsibility:

```text
MLNexus/
├── backend/                     # FastAPI REST API + AutoML Core Engine
│   ├── app/
│   │   ├── main.py              # FastAPI app initialization, CORS, router registration, lifespan
│   │   ├── core/                # App configuration, constants, logging, exceptions
│   │   ├── db/                  # SQLAlchemy engine, ORM models, CRUD helpers
│   │   ├── schemas/             # Pydantic request/response DTOs for API validation
│   │   ├── api/                 # Versioned REST route handlers (/api/v1/...)
│   │   ├── ml/                  # Pure AutoML Engine (independent of HTTP/FastAPI)
│   │   │   ├── profiler.py
│   │   │   ├── cleaner.py
│   │   │   ├── feature_engineer.py
│   │   │   ├── task_detector.py
│   │   │   ├── registry.py
│   │   │   ├── selector.py
│   │   │   ├── trainer.py
│   │   │   ├── optimizer.py
│   │   │   ├── evaluator.py
│   │   │   └── explainer.py
│   │   └── services/            # Orchestration layer connecting API, DB, storage, and ML engine
│   └── requirements.txt         # Backend Python dependencies
│
├── database/                    # Persistent local storage (git-ignored raw data & artifacts)
│   ├── mlnexus.db               # SQLite database (metadata, jobs, runs, metrics, versions)
│   ├── uploads/                 # Raw uploaded dataset files (named by dataset UUID)
│   ├── cleaned/                 # Approved cleaned dataset snapshots
│   ├── artifacts/               # Serialized trained pipeline bundles (.joblib / .pkl)
│   └── reports/                 # Generated profiling & experiment evaluation reports (.json/.html)
│
├── frontend/                    # Web UI (Phase 2 — built after backend API is verified)
│   ├── src/
│   │   ├── app/ or pages/       # Stage-based pages (Upload, Profile, Clean, Train, Leaderboard, Predict)
│   │   ├── components/          # Reusable UI cards, data tables, Plotly chart wrappers
│   │   ├── services/            # Typed API client calling FastAPI backend endpoints
│   │   └── types/               # TypeScript interfaces matching backend Pydantic schemas
│   └── package.json
│
├── tests/                       # Automated backend & ML pipeline tests
│   ├── test_profiler_cleaner.py # Data quality, leakage checks, unseen categories
│   ├── test_ml_engine.py        # Task detection, selection, training, optimization, XAI
│   └── test_api.py              # End-to-end FastAPI endpoint tests
│
└── docs/                        # Project documentation, diagrams, and minor project report assets
```

---

## 5. Role of Each File (Backend-First Blueprint)

### 5.1 Application Entry & Configuration (`backend/app/`)

- **`backend/app/main.py`**: Creates the `FastAPI` instance, configures CORS for the frontend, mounts `/api/v1` routers, initializes the SQLite database tables on startup, and exposes `/health`.
- **`backend/app/core/config.py`**: Centralizes paths (`database/uploads`, `database/artifacts`, SQLite URL), upload size limits, default CV folds, random seed (`42`), and per-model timeout settings.
- **`backend/app/core/exceptions.py`**: Defines custom domain errors (e.g., `DatasetValidationError`, `UnsupportedTaskError`, `ArtifactNotFoundError`) mapped to clean HTTP status codes (`400`, `404`, `422`, `500`).

### 5.2 Database & Persistence (`backend/app/db/`)

- **`backend/app/db/session.py`**: Configures SQLAlchemy `Engine`, `SessionLocal`, and dependency injection (`get_db()`) pointing to `database/mlnexus.db`.
- **`backend/app/db/models.py`**: Defines relational tables:
  - `Dataset`: `id`, `filename`, `file_path`, `rows`, `cols`, `quality_score`, `profile_json`, `created_at`.
  - `CleaningRun`: `id`, `dataset_id`, `actions_json`, `cleaned_path`, `approved`, `created_at`.
  - `Experiment`: `id`, `dataset_id`, `target_col`, `task_type`, `metric`, `status` (`pending` / `running` / `completed` / `failed`), `progress`, `config_json`, `created_at`.
  - `ModelRun`: `id`, `experiment_id`, `model_name`, `family`, `metrics_json`, `cv_scores_json`, `best_params_json`, `train_time_sec`, `artifact_path`, `is_winner`.
- **`backend/app/db/repository.py`**: Clean CRUD functions to create/update datasets, jobs, and model leaderboard rows without raw SQL scattered across endpoints.

### 5.3 API Schemas & Routes (`backend/app/schemas/` & `backend/app/api/`)

- **`backend/app/schemas/dataset.py`, `experiment.py`, `prediction.py`**: Pydantic models defining exact JSON inputs and outputs (dataset upload response, quality report, cleaning plan approval, training launch request, leaderboard response, single/batch prediction payload).
- **`backend/app/api/datasets.py`**:
  - `POST /api/v1/datasets/upload` — Uploads CSV/TSV/Excel, validates, profiles, computes quality score (0–100), saves to `database/uploads/`, records in SQLite.
  - `GET /api/v1/datasets/{id}/profile` — Returns column stats, correlations, warnings, and suggested cleaning plan.
  - `POST /api/v1/datasets/{id}/clean` — Applies user-approved cleaning actions and saves a reviewable diff summary.
- **`backend/app/api/experiments.py`**:
  - `POST /api/v1/experiments/run` — Starts a background AutoML training + optimization job and returns `experiment_id`.
  - `GET /api/v1/experiments/{id}/status` — Returns live progress percentage, current stage, and completed models count.
  - `GET /api/v1/experiments/{id}/results` — Returns leaderboard, winning model details, evaluation plots data, and feature importance.
- **`backend/app/api/models.py`**:
  - `GET /api/v1/models/{run_id}/explain` — Returns global feature importance + SHAP explanation data (and local explanation for a sample row).
  - `GET /api/v1/models/{run_id}/download` — Downloads the serialized `.joblib` / `.pkl` pipeline artifact.
  - `POST /api/v1/models/{run_id}/predict` — Runs single-record JSON prediction through the saved preprocessing + model pipeline (returns prediction, probabilities, and top feature contributions).
  - `POST /api/v1/models/{run_id}/predict-batch` — Accepts a CSV file and returns predictions for all rows.

### 5.4 Services Layer (`backend/app/services/`)

- **`backend/app/services/dataset_service.py`**: Coordinates file validation, storage in `database/uploads/`, calling `profiler.py`, and persisting results in SQLite.
- **`backend/app/services/automl_service.py`**: Orchestrates background execution of the 8-stage AutoML workflow: loads dataset → splits data → calls `task_detector` → `selector` → `trainer` → `optimizer` → `evaluator` → `explainer` → saves winning artifact to `database/artifacts/` and updates SQLite job progress at each step.
- **`backend/app/services/inference_service.py`**: Loads cached/saved model bundles from `database/artifacts/`, validates incoming feature schemas against `col_info`, executes `pipeline.predict()`, and handles target inverse-transformation.

### 5.5 AutoML Core Engine (`backend/app/ml/`)

Keeping ML logic pure Python (zero FastAPI imports) makes it easy to unit-test and reuse:

- **`profiler.py` (Module 1 — Intelligent Data Profiling)**: Reads CSV/TSV/Excel safely; infers true column types (numeric, categorical, datetime, text, ID); computes missing %, duplicates, skewness, IQR/Z-score outliers, high-cardinality flags, target correlations, class imbalance ratio, potential data leakage; calculates a **0–100 Data Quality Score**.
- **`cleaner.py` (Module 2 — Intelligent Data Cleaning)**: Builds a structured **Cleaning Plan** (deduplication, constant-column drop, ID exclusion, outlier capping, type coercion) with an auditable changelog (`before` vs. `after` stats) for human-in-the-loop approval before training.
- **`feature_engineer.py` (Module 3 — Automated Feature Engineering)**: Constructs leakage-safe `ColumnTransformer` pipelines: datetime part extraction, missingness indicators, numeric imputation + scaling (`StandardScaler` / `RobustScaler` / `MinMaxScaler`), categorical imputation + encoding (One-Hot for low cardinality, Ordinal/Frequency/Target encoding for high cardinality), optional polynomial/interaction features, and variance/correlation/mutual-information feature selection.
- **`task_detector.py` (Module 4 — Automatic Problem Detection)**: Inspects target column (or absence of target) to classify the task into `binary_classification`, `multiclass_classification`, `regression`, `clustering`, or `anomaly_detection` (and flags datetime columns for forecasting opportunities).
- **`registry.py` (Algorithm Catalogue)**: Central metadata dictionary of supported algorithms, storing each model's family (`linear`, `tree`, `boosting`, `svm`, `instance`, `neural`, `clustering`, `dim_reduction`, `anomaly`), whether it requires feature scaling, whether it supports `class_weight`, hyperparameter search space, and computational cost tier.
- **`selector.py` (Module 5 — Intelligent Algorithm Selection Engine)**: Extracts dataset meta-features (`n_rows`, `n_features`, `cat_ratio`, `imbalance_ratio`, `sparsity`, `linearity_score`) and applies rule-based + meta-feature filtering to shortlist the most promising candidate models from `registry.py`.
- **`trainer.py` (Module 6 — Model Training Engine)**: Splits train/test (stratified for classification), runs k-fold / stratified k-fold CV on training folds, fits each shortlisted model inside its leakage-safe pipeline, enforces per-model timeouts, and records training/inference latency.
- **`optimizer.py` (Module 7 — Automated Hyperparameter Optimization)**: Takes the top-$k$ preliminary candidates (e.g., top 3 from `trainer.py`) and tunes them using `Optuna` (or `HalvingRandomSearchCV`) within a user-configured time/trial budget, strictly via CV on training data.
- **`evaluator.py` (Module 8 — Multi-Metric Evaluation Engine)**: Computes task-specific metrics (Classification: Accuracy, Precision, Recall, Weighted/Macro F1, ROC-AUC, PR-AUC, Confusion Matrix; Regression: MAE, MSE, RMSE, R², MAPE; Unsupervised: Silhouette, Calinski-Harabasz, Davies-Bouldin), detects overfitting (`train_score - val_score`), and ranks the final leaderboard by the user's chosen objective.
- **`explainer.py` (Module 9 — Explainable AI Engine)**: Computes global feature importance (SHAP values for trees/linear models, fallback to `permutation_importance`), local single-prediction contributions, and serialized model bundle metadata.

---

## 6. Complete End-to-End Workflow

### 6.1 High-Level Pipeline Flowchart

```mermaid
flowchart TD
    U["User Uploads Raw Dataset (CSV / TSV / Excel)"] --> P["1. Data Profiling & Quality Score (0-100)"]
    P --> R["2. Review Diagnostics & Suggested Cleaning Plan"]
    R -->|"Human-in-the-Loop Approval"| C["3. Apply Auditable Cleaning (Deduplicate, Drop IDs/Constants)"]
    C --> TD["4. Auto Task Detection (Clf / Reg / Cluster / Anomaly)"]
    TD --> SP["5. Leakage-Safe Split (Stratified / Standard Train-Test)"]
    SP --> SEL["6. Intelligent Algorithm Selection (Meta-Features -> Shortlist)"]
    SEL --> TR["7. Train & CV Candidate Pipelines (Impute + Encode + Scale inside Folds)"]
    TR --> OPT["8. Hyperparameter Optimization (Optuna on Top Candidates)"]
    OPT --> EV["9. Multi-Metric Evaluation & Winner Selection"]
    EV --> XAI["10. Explainability (SHAP / Permutation Importance / Plots)"]
    XAI --> DEP["11. Export Bundle (.joblib) & Serve Live FastAPI /predict"]
```

### 6.2 Client–Backend–Database Interaction Sequence

```mermaid
sequenceDiagram
    actor User
    participant FE as Frontend UI
    participant API as FastAPI Backend
    participant DB as SQLite + database/
    participant ML as AutoML Core Engine

    User->>FE: Upload raw dataset
    FE->>API: POST /api/v1/datasets/upload
    API->>DB: Save raw file in database/uploads/
    API->>ML: Run profiler.py (quality score + warnings)
    ML-->>API: Profile report & suggested cleaning plan
    API->>DB: Insert Dataset record
    API-->>FE: Return dataset_id, quality_score, profile

    User->>FE: Review & approve cleaning + target + metric
    FE->>API: POST /api/v1/datasets/{id}/clean
    API->>ML: Run cleaner.py
    API->>DB: Save cleaned snapshot & CleaningRun
    FE->>API: POST /api/v1/experiments/run
    API->>DB: Create Experiment (status=running)
    API-->>FE: Return experiment_id (202 Accepted)

    loop Background Training Job
        ML->>ML: Split -> Select -> Train/CV -> Optuna Tune -> Evaluate -> SHAP
        ML->>DB: Update Experiment progress & ModelRun rows
        FE->>API: GET /api/v1/experiments/{id}/status
        API-->>FE: Progress % & stage updates
    end

    API->>DB: Save winning pipeline in database/artifacts/
    FE->>API: GET /api/v1/experiments/{id}/results
    API-->>FE: Leaderboard, plots, SHAP insights
    User->>FE: Test single/batch prediction or download model
    FE->>API: POST /api/v1/models/{run_id}/predict
    API-->>FE: Prediction + confidence + feature contributions
```

---

## 7. Minor Project Scope vs. Major Project Extensions

To ensure the **Minor Project** is 100% functional, well-tested, and demo-ready (rather than half-finished), we divide capabilities into **Minor Project Core (Build Now)** and **Future / Major Project Extensions**:

| Area | Minor Project Core (Build First) | Future / Major Extensions |
|---|---|---|
| **Data Input** | CSV, TSV, Excel (`.xlsx`), SQLite/sample datasets | Live SQL connectors, S3/MinIO |
| **Task Types** | Binary & Multiclass Classification, Regression, Clustering, Anomaly Detection | Time-Series Forecasting (ARIMA/Prophet/LSTM), NLP Transformers, Recommenders |
| **Algorithms** | 12–16 well-tested `scikit-learn` + `XGBoost`/`LightGBM` models with proper pipelines | CatBoost, PyTorch CNN/RNN/Autoencoders, Multi-model Ensembling/Stacking |
| **Selection & Tuning** | Meta-feature rule-based Algorithm Selector + Optuna/GridSearch budget tuning | Historical Meta-Learning recommender trained across 100+ past runs |
| **Explainability** | Global Feature Importance, Permutation Importance, SHAP summary & local contributions, Confusion Matrix, Residuals, PCA Cluster Map | LIME, Partial Dependence Plots, Fairness/Bias auditing |
| **Deployment & Ops** | FastAPI `/predict` & `/predict-batch`, `.joblib`/`.pkl` export, SQLite experiment history | Data/Concept Drift Monitoring, Auth/RBAC, Docker + Celery/Redis |

---

## 8. Phased Implementation Plan (Backend-First)

1. **Phase 1 — Backend Foundation & Database**: Set up Python environment, `database/` folders, SQLite ORM models (`Dataset`, `CleaningRun`, `Experiment`, `ModelRun`), FastAPI app skeleton, and `/health`.
2. **Phase 2 — Data Profiling & Cleaning API**: Implement `profiler.py` (0–100 quality score, leakage/ID/outlier checks) and `cleaner.py` + dataset upload/profile/clean endpoints.
3. **Phase 3 — AutoML Core Engine**: Implement `task_detector.py`, `feature_engineer.py`, `registry.py`, `selector.py`, `trainer.py`, `optimizer.py`, `evaluator.py`, and `explainer.py`.
4. **Phase 4 — Experiment & Prediction Endpoints**: Wire background training jobs, progress polling, leaderboard retrieval, model download, and `/predict` + `/predict-batch` endpoints, plus `pytest` verification.
5. **Phase 5 — Frontend Web UI**: Build the interactive multi-stage frontend consuming the verified FastAPI REST API.
