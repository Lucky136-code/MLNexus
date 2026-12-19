import { useEffect, useState } from "react";
import { AnalyzingOverlay } from "./components/AnalyzingOverlay";
import { ConfigureTrainStage } from "./components/ConfigureTrainStage";
import { LandingPage } from "./components/LandingPage";
import { ProfileCleanStage } from "./components/ProfileCleanStage";
import { ResultsExplainStage } from "./components/ResultsExplainStage";
import type { StudioStage } from "./components/StepperHeader";
import { UploadStage } from "./components/UploadStage";
import { api } from "./services/api";
import type {
  CleaningActionItem,
  CleaningPlanRequest,
  DatasetProfilePayload,
  DatasetSummary,
  ExperimentResultsResponse,
  ExperimentRunRequest,
  ExperimentStatusResponse,
  TaskType,
} from "./types/automl";

interface ActiveDatasetState {
  id: string;
  filename: string;
  nRows: number;
  nCols: number;
  qualityScore: number;
  hasCleanedVersion: boolean;
  preview: Record<string, unknown>[];
  profile: DatasetProfilePayload;
  cleaningPlan: CleaningPlanRequest;
  lastActions: CleaningActionItem[];
  targetCol: string;
  taskType: TaskType;
}

export function App() {
  const [stage, setStage] = useState<StudioStage>(0);
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);
  const [recentDatasets, setRecentDatasets] = useState<DatasetSummary[]>([]);
  const [dataset, setDataset] = useState<ActiveDatasetState | null>(null);
  const [experimentStatus, setExperimentStatus] = useState<ExperimentStatusResponse | null>(null);
  const [results, setResults] = useState<ExperimentResultsResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [analyzingFile, setAnalyzingFile] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshDatasets = async () => {
    try {
      const list = await api.listDatasets();
      setRecentDatasets(list);
    } catch {
      // ignore initial failure if backend is offline
    }
  };

  useEffect(() => {
    api
      .health()
      .then(() => {
        setBackendHealthy(true);
        return refreshDatasets();
      })
      .catch(() => setBackendHealthy(false));
  }, []);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [stage]);

  // Poll running experiment status
  useEffect(() => {
    if (!experimentStatus) return;
    if (experimentStatus.status !== "pending" && experimentStatus.status !== "running") return;

    const timer = window.setInterval(async () => {
      try {
        const next = await api.getExperimentStatus(experimentStatus.experiment_id);
        setExperimentStatus(next);
        if (next.status === "completed") {
          const res = await api.getExperimentResults(next.experiment_id);
          setResults(res);
        } else if (next.status === "failed") {
          setError(next.error_message || "AutoML experiment failed");
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to poll experiment status");
      }
    }, 1000);

    return () => window.clearInterval(timer);
  }, [experimentStatus, stage]);

  const handleUploadFile = async (file: File) => {
    setBusy(true);
    setAnalyzingFile(file.name);
    setError(null);
    try {
      const [res] = await Promise.all([
        api.uploadDataset(file),
        new Promise((resolve) => window.setTimeout(resolve, 1600)),
      ]);
      setDataset({
        id: res.id,
        filename: res.filename,
        nRows: res.n_rows,
        nCols: res.n_cols,
        qualityScore: res.quality_score,
        hasCleanedVersion: false,
        preview: res.preview,
        profile: res.profile,
        cleaningPlan: res.suggested_cleaning,
        lastActions: [],
        targetCol: res.profile.quality_report.recommended_target ?? "",
        taskType: "auto",
      });
      setResults(null);
      setExperimentStatus(null);
      setStage(2);
      await refreshDatasets();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setAnalyzingFile(null);
      setBusy(false);
    }
  };

  const handleSelectExisting = async (datasetId: string) => {
    setBusy(true);
    setError(null);
    try {
      const data = await api.getDatasetProfile(datasetId, false);
      setDataset({
        id: data.id,
        filename: data.filename,
        nRows: data.n_rows,
        nCols: data.n_cols,
        qualityScore: data.quality_score,
        hasCleanedVersion: data.has_cleaned_version,
        preview: data.preview,
        profile: data.profile,
        cleaningPlan: data.profile.suggested_cleaning,
        lastActions: [],
        targetCol: data.profile.quality_report.recommended_target ?? "",
        taskType: "auto",
      });
      setResults(null);
      setExperimentStatus(null);
      try {
        const exps = await api.listExperiments(datasetId);
        const latestCompleted = exps.find((e) => e.status === "completed");
        if (latestCompleted) {
          setExperimentStatus(latestCompleted);
          const res = await api.getExperimentResults(latestCompleted.experiment_id);
          setResults(res);
        }
      } catch {
        // leave empty if none yet
      }
      setStage(2);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load dataset");
    } finally {
      setBusy(false);
    }
  };

  const handleApplyCleaning = async (plan: CleaningPlanRequest) => {
    if (!dataset) return;
    setBusy(true);
    setError(null);
    try {
      const cleanRes = await api.cleanDataset(dataset.id, plan);
      const refreshed = await api.getDatasetProfile(dataset.id, true);
      setDataset({
        ...dataset,
        nRows: cleanRes.rows_after,
        nCols: cleanRes.cols_after,
        qualityScore: cleanRes.quality_score_after,
        hasCleanedVersion: true,
        preview: refreshed.preview,
        profile: cleanRes.profile,
        cleaningPlan: plan,
        lastActions: cleanRes.actions_applied,
      });
      await refreshDatasets();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Cleaning failed");
    } finally {
      setBusy(false);
    }
  };

  const handleLaunchExperiment = async (req: ExperimentRunRequest) => {
    setBusy(true);
    setError(null);
    setResults(null);
    try {
      const launched = await api.runExperiment(req);
      const initialStatus = await api.getExperimentStatus(launched.experiment_id);
      setExperimentStatus(initialStatus);
      if (initialStatus.status === "completed") {
        const res = await api.getExperimentResults(launched.experiment_id);
        setResults(res);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not launch AutoML experiment");
    } finally {
      setBusy(false);
    }
  };

  if (stage === 0) {
    return (
      <>
        {analyzingFile && <AnalyzingOverlay filename={analyzingFile} />}
        <LandingPage
          backendHealthy={backendHealthy}
          recentDatasets={recentDatasets}
          onQuickUpload={handleUploadFile}
          onSelectDataset={handleSelectExisting}
          loading={busy}
          error={error}
        />
      </>
    );
  }

  return (
    <div
      className={`flex min-h-screen w-full flex-col ${
        stage >= 2 ? "bg-[#f6f1ee]" : "bg-[#2b2e34]"
      }`}
    >
      {analyzingFile && <AnalyzingOverlay filename={analyzingFile} />}

      <main className="w-full flex-1">
            {error && stage !== 1 && (
              <div className="mx-auto mb-4 mt-4 max-w-[1400px] rounded-xl border border-rose-400/40 bg-rose-950/90 px-4 py-3 text-sm font-medium text-rose-200">
                {error}
              </div>
            )}

            {stage === 1 && (
              <UploadStage
                recentDatasets={recentDatasets}
                onUploadFile={handleUploadFile}
                onSelectExisting={handleSelectExisting}
                onBack={() => setStage(0)}
                loading={busy}
                error={error}
              />
            )}

            {stage === 2 && dataset && (
              <ProfileCleanStage
                filename={dataset.filename}
                nRows={dataset.nRows}
                nCols={dataset.nCols}
                qualityScore={dataset.qualityScore}
                preview={dataset.preview}
                profile={dataset.profile}
                cleaningPlan={dataset.cleaningPlan}
                hasCleanedVersion={dataset.hasCleanedVersion}
                lastActions={dataset.lastActions}
                targetCol={dataset.targetCol}
                taskType={dataset.taskType}
                onChangeTarget={(t) => setDataset((prev) => (prev ? { ...prev, targetCol: t } : prev))}
                onChangeTaskType={(tt) =>
                  setDataset((prev) => (prev ? { ...prev, taskType: tt } : prev))
                }
                onUpdateCleaningPlan={(nextPlan) =>
                  setDataset((prev) => (prev ? { ...prev, cleaningPlan: nextPlan } : prev))
                }
                onApplyCleaning={handleApplyCleaning}
                onBackToUpload={() => setStage(1)}
                onProceedToTrain={() => setStage(3)}
                loading={busy}
              />
            )}

            {stage === 3 && dataset && (
              <ConfigureTrainStage
                datasetId={dataset.id}
                filename={dataset.filename}
                nRows={dataset.nRows}
                nCols={dataset.nCols}
                qualityScore={dataset.qualityScore}
                hasCleanedVersion={dataset.hasCleanedVersion}
                profile={dataset.profile}
                cleaningPlan={dataset.cleaningPlan}
                targetCol={dataset.targetCol}
                taskType={dataset.taskType}
                experimentStatus={experimentStatus}
                results={results}
                onLaunch={handleLaunchExperiment}
                onBackToClean={() => setStage(2)}
                onOpenResults={(mode) => setStage(mode === "xai" ? 5 : 4)}
                launching={busy}
              />
            )}

            {(stage === 4 || stage === 5) && results && (
              <ResultsExplainStage
                mode={stage === 4 ? "leaderboard" : "xai"}
                results={results}
                sampleRow={dataset?.preview?.[0]}
                onGoToXai={() => setStage(5)}
                onBackToLeaderboard={() => setStage(4)}
                onBackToArena={() => setStage(3)}
              />
            )}
        </main>
    </div>
  );
}

export default App;
