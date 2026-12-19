import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Clock,
  Cpu,
  Database,
  Layers,
  Loader2,
  Play,
  ShieldCheck,
  Sliders,
  Trophy,
} from "lucide-react";
import type {
  CleaningPlanRequest,
  DatasetProfilePayload,
  ExperimentResultsResponse,
  ExperimentRunRequest,
  ExperimentStatusResponse,
  ModelRunSummary,
  ScalerType,
  SelectionMode,
  TaskType,
} from "../types/automl";

interface ConfigureTrainStageProps {
  datasetId: string;
  filename: string;
  nRows: number;
  nCols: number;
  qualityScore: number;
  hasCleanedVersion: boolean;
  profile: DatasetProfilePayload;
  cleaningPlan: CleaningPlanRequest;
  targetCol: string;
  taskType: TaskType;
  experimentStatus: ExperimentStatusResponse | null;
  results: ExperimentResultsResponse | null;
  onLaunch: (req: ExperimentRunRequest) => Promise<void>;
  onBackToClean: () => void;
  onOpenResults: (mode: "leaderboard" | "xai") => void;
  launching: boolean;
}

type InspectorView = "model" | "setup";
type PipelineNodeId = "clean" | "features" | "arena" | "winner" | "xai";

const CANDIDATE_NAMES: Record<string, string[]> = {
  classification: [
    "XGBoost",
    "LightGBM",
    "Random Forest",
    "Extra Trees",
    "Gradient Boosting",
    "HistGradientBoosting",
    "Logistic Regression",
    "SVM (RBF Kernel)",
    "Linear SVM",
    "MLP Neural Network",
    "Decision Tree",
    "K-Nearest Neighbors",
    "Gaussian Naive Bayes",
    "Linear Discriminant Analysis",
    "Ridge Classifier",
  ],
  regression: [
    "XGBoost Regressor",
    "LightGBM Regressor",
    "Random Forest Regressor",
    "Extra Trees Regressor",
    "Gradient Boosting Regressor",
    "HistGradientBoosting Regressor",
    "Ridge Regression",
    "Lasso Regression",
    "Elastic Net",
    "Linear Regression",
    "SVR (RBF Kernel)",
    "MLP Regressor",
    "K-Nearest Neighbors Regressor",
    "Decision Tree Regressor",
  ],
  clustering: [
    "K-Means",
    "Mini-Batch K-Means",
    "Agglomerative Clustering",
    "DBSCAN",
    "Gaussian Mixture",
    "BIRCH",
  ],
  anomaly_detection: ["Isolation Forest", "Local Outlier Factor", "One-Class SVM"],
};

function formatScoreValue(score: number | undefined | null, metric?: string): string {
  if (score === undefined || score === null || Number.isNaN(score)) return "—";
  if (metric === "rmse" || metric === "mae" || metric === "mape") {
    return score.toFixed(3);
  }
  if (score >= 0 && score <= 1.0001) {
    return `${(score * 100).toFixed(1)}%`;
  }
  return score.toFixed(3);
}

function getScoreTier(
  score: number,
  minScore: number,
  maxScore: number,
  higherBetter: boolean
): "high" | "mid" | "low" {
  const span = Math.max(1e-6, maxScore - minScore);
  const norm = higherBetter ? (score - minScore) / span : (maxScore - score) / span;
  if (norm >= 0.66) return "high";
  if (norm >= 0.33) return "mid";
  return "low";
}

function MiniScoreBars({ tier }: { tier: "high" | "mid" | "low" | "pending" }) {
  const colors =
    tier === "high"
      ? ["bg-emerald-600", "bg-emerald-600", "bg-emerald-600"]
      : tier === "mid"
      ? ["bg-[#94a0b8]", "bg-[#94a0b8]", "bg-[#e5e8ee]"]
      : tier === "low"
      ? ["bg-[#d49a91]", "bg-[#e5e8ee]", "bg-[#e5e8ee]"]
      : ["bg-[#4e6778] animate-pulse", "bg-[#d6dce5]", "bg-[#eceef2]"];

  return (
    <span className="inline-flex items-center gap-0.5">
      {colors.map((cls, i) => (
        <span key={i} className={`h-2 w-1.5 rounded-[1px] ${cls}`} />
      ))}
    </span>
  );
}

function DotMatrixHistogram({
  scores,
  selectedIdx,
}: {
  scores: { label: string; norm: number }[];
  selectedIdx: number;
}) {
  const cols =
    scores.length > 0
      ? scores.slice(0, 14)
      : Array.from({ length: 12 }, (_, i) => ({
          label: `Pending ${i + 1}`,
          norm: 0.25 + ((i * 23) % 70) / 100,
        }));
  return (
    <div className="flex h-12 items-end gap-1.5">
      {cols.map((col, idx) => {
        const dots = Math.max(1, Math.min(6, Math.round(col.norm * 6)));
        const active = idx === selectedIdx;
        return (
          <div key={idx} className="flex flex-col-reverse gap-1" title={col.label}>
            {[...Array(6)].map((_, rowIdx) => {
              const lit = rowIdx < dots;
              return (
                <span
                  key={rowIdx}
                  className={`h-1.5 w-1.5 rounded-full transition-all duration-300 ${
                    !lit
                      ? "bg-[#ece9e6]"
                      : active
                      ? "bg-[#4e6778]"
                      : "bg-[#94a0b8]"
                  }`}
                />
              );
            })}
          </div>
        );
      })}
    </div>
  );
}

/** Workbook-styled Multi-Process Compute Unit */
function MachineProcessRack({
  filename,
  nRows,
  nCols,
  qualityScore,
  grade,
  isRunning,
  hasResults,
  progress,
}: {
  filename: string;
  nRows: number;
  nCols: number;
  qualityScore: number;
  grade: string;
  isRunning: boolean;
  hasResults: boolean;
  progress: number;
}) {
  const processes = [
    { label: "INGEST & CLEAN", done: true, pct: 100 },
    {
      label: "SPLIT & PREPROC",
      done: !isRunning || progress >= 20,
      pct: isRunning ? Math.min(100, progress * 3) : 100,
    },
    {
      label: "CV BENCHMARK",
      done: hasResults,
      pct: hasResults ? 100 : isRunning ? Math.max(15, progress) : 0,
    },
    {
      label: "OPTUNA TUNING",
      done: hasResults,
      pct: hasResults ? 100 : isRunning && progress >= 70 ? progress : 12,
    },
  ];

  return (
    <div className="border border-[#d6dce5] bg-white text-left shadow-sm">
      <div className="font-arial-bold flex items-center justify-between bg-[#94a0b8] px-3 py-1.5 text-[10.5px] uppercase tracking-wider text-white">
        <span>COMPUTE UNIT</span>
        <span
          className={`h-2 w-2 rounded-full ${
            isRunning
              ? "animate-ping bg-[#e6c4be]"
              : hasResults
              ? "bg-emerald-300"
              : "bg-white"
          }`}
        />
      </div>

      <div className="p-3">
        <div className="border-b border-[#eceef2] pb-2">
          <p className="font-arial-rounded truncate text-[14px] text-[#4e5d70]">{filename}</p>
          <p className="text-[10.5px] text-[#6d7787]">
            {nRows.toLocaleString()} rows × {nCols} cols
          </p>
        </div>

        <div className="mt-2.5 space-y-2">
          {processes.map((proc) => (
            <div key={proc.label} className="space-y-1">
              <div className="flex items-center justify-between text-[9.5px]">
                <span className="font-arial-bold text-[#3a4250]">{proc.label}</span>
                <span
                  className={`font-arial-bold ${
                    proc.done
                      ? "text-emerald-700"
                      : isRunning
                      ? "text-[#4e6778]"
                      : "text-[#8e97a4]"
                  }`}
                >
                  {proc.done ? "OK" : isRunning ? "BUSY" : "IDLE"}
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden bg-[#f0ece9]">
                <div
                  className={`h-full transition-all duration-500 ${
                    proc.done
                      ? "bg-[#94a0b8]"
                      : isRunning
                      ? "animate-pulse bg-[#4e6778]"
                      : "bg-[#d6dce5]"
                  }`}
                  style={{ width: `${proc.pct}%` }}
                />
              </div>
            </div>
          ))}
        </div>

        <div className="mt-3 flex items-center justify-between border-t border-[#eceef2] bg-[#e6c4be]/55 px-2 py-1 text-[10.5px]">
          <span className="font-arial-bold text-[#2a313d]">
            QA {Math.round(qualityScore)}%
          </span>
          <span className="text-[#5a4e4c]">{grade}</span>
        </div>
      </div>
    </div>
  );
}

export function ConfigureTrainStage({
  datasetId,
  filename,
  nRows,
  nCols,
  qualityScore,
  hasCleanedVersion,
  profile,
  cleaningPlan,
  targetCol,
  taskType,
  experimentStatus,
  results,
  onLaunch,
  onBackToClean,
  onOpenResults,
  launching,
}: ConfigureTrainStageProps) {
  const qr = profile.quality_report;
  const [activeNode, setActiveNode] = useState<PipelineNodeId>("arena");
  const [inspectorView, setInspectorView] = useState<InspectorView>("model");
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);

  const [selectionMode, setSelectionMode] = useState<SelectionMode>("exhaustive");
  const [feMode, setFeMode] = useState<"auto" | "hitl">("auto");
  const [usePoly, setUsePoly] = useState(false);
  const [handleImbalance, setHandleImbalance] = useState(true);
  const [clipOutliers, setClipOutliers] = useState(cleaningPlan.outlier_strategy !== "none");
  const [scalerType, setScalerType] = useState<ScalerType>("auto");
  const [cvFolds, setCvFolds] = useState(3);
  const [enableTuning, setEnableTuning] = useState(true);

  const autoLaunchedRef = useRef<string | null>(null);

  const isRunning =
    launching ||
    experimentStatus?.status === "pending" ||
    experimentStatus?.status === "running";

  const triggerEvaluation = (modeOverride?: SelectionMode) => {
    const unsupervised =
      taskType === "clustering" || taskType === "anomaly_detection" || !targetCol;
    const isAutoFe = feMode === "auto";
    return onLaunch({
      dataset_id: datasetId,
      use_cleaned: hasCleanedVersion,
      target_col: unsupervised ? null : targetCol,
      task_type: taskType,
      optimization_metric: null,
      selection_mode: modeOverride ?? selectionMode,
      test_size: 0.2,
      cv_folds: cvFolds,
      enable_tuning: enableTuning,
      tuning_trials: 8,
      top_k_to_tune: 2,
      exclude_columns: cleaningPlan.drop_columns,
      use_polynomial_features: isAutoFe ? false : usePoly,
      handle_imbalance: isAutoFe ? true : handleImbalance,
      scaler_type: isAutoFe ? "auto" : scalerType,
      clip_outliers: isAutoFe ? cleaningPlan.outlier_strategy !== "none" : clipOutliers,
    });
  };

  useEffect(() => {
    if (autoLaunchedRef.current === datasetId) return;
    if (results || experimentStatus) {
      autoLaunchedRef.current = datasetId;
      return;
    }
    autoLaunchedRef.current = datasetId;
    void triggerEvaluation("exhaustive");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetId]);

  const leaderboard = results?.leaderboard ?? [];
  const winner = results?.winner ?? (leaderboard.length > 0 ? leaderboard[0] : null);

  const inspectedModel: ModelRunSummary | null = useMemo(() => {
    if (leaderboard.length === 0) return null;
    if (selectedModelId) {
      const found = leaderboard.find((m) => m.id === selectedModelId);
      if (found) return found;
    }
    return winner;
  }, [leaderboard, selectedModelId, winner]);

  const resolvedTaskGroup = useMemo(() => {
    const t = results?.task_type ?? experimentStatus?.task_type ?? qr.recommended_task;
    if (t.includes("classification")) return "classification";
    if (t.includes("regression")) return "regression";
    if (t.includes("clustering")) return "clustering";
    if (t.includes("anomaly")) return "anomaly_detection";
    return "classification";
  }, [experimentStatus?.task_type, qr.recommended_task, results?.task_type]);

  const algoArcItems = useMemo(() => {
    if (leaderboard.length > 0) {
      const scores = leaderboard.map((m) => m.cv_scores?.mean ?? m.primary_score);
      const minS = Math.min(...scores);
      const maxS = Math.max(...scores);
      const higherBetter = !["rmse", "mae", "mape"].includes(results?.optimization_metric ?? "");
      return leaderboard.map((m, idx) => {
        const displayScore = m.cv_scores?.mean ?? m.primary_score;
        return {
          id: m.id,
          name: m.model_name,
          family: m.family,
          score: displayScore,
          formattedScore: formatScoreValue(displayScore, results?.optimization_metric),
          tier: getScoreTier(displayScore, minS, maxS, higherBetter),
          isWinner: m.is_winner || idx === 0,
          model: m,
        };
      });
    }

    const placeholders = CANDIDATE_NAMES[resolvedTaskGroup] ?? CANDIDATE_NAMES.classification;
    return placeholders.map((name, idx) => ({
      id: `pending-${idx}`,
      name,
      family: "Candidate",
      score: 0,
      formattedScore: isRunning ? "Testing" : "Queued",
      tier: "pending" as const,
      isWinner: false,
      model: null as ModelRunSummary | null,
    }));
  }, [isRunning, leaderboard, resolvedTaskGroup, results?.optimization_metric]);

  const svgW = 1060;
  const svgH = 760;
  const machineCenter = { x: 112, y: 380 };
  const activeFeatureCount = Math.max(
    0,
    profile.columns.length - cleaningPlan.drop_columns.length - (targetCol ? 1 : 0)
  );

  const midNodes: { id: PipelineNodeId; y: number; step: string; title: string; sub: string }[] = [
    {
      id: "clean",
      y: 126,
      step: "STAGE 01",
      title: hasCleanedVersion ? "Data Cleaned" : "Data Prepared",
      sub: `${cleaningPlan.drop_columns.length} cols dropped`,
    },
    {
      id: "features",
      y: 253,
      step: "STAGE 02",
      title: feMode === "auto" ? "Auto Features" : "Custom Features",
      sub: `${activeFeatureCount} active fields`,
    },
    {
      id: "arena",
      y: 380,
      step: "STAGE 03",
      title: `${algoArcItems.length} Algorithms`,
      sub: results ? "Scored & ranked" : isRunning ? "Sweeping..." : "Ready",
    },
    {
      id: "winner",
      y: 507,
      step: "STAGE 04",
      title: winner ? winner.model_name : "Selecting Best",
      sub: winner
        ? `${formatScoreValue(winner.cv_scores?.mean ?? winner.primary_score, results?.optimization_metric)} CV score`
        : "Evaluating",
    },
    {
      id: "xai",
      y: 634,
      step: "STAGE 05",
      title: "XAI & Export",
      sub: results ? "Ready to deploy" : "Pending winner",
    },
  ];

  const leafCoords = useMemo(() => {
    const count = algoArcItems.length;
    return algoArcItems.map((item, idx) => {
      const t = count <= 1 ? 0.5 : idx / (count - 1);
      const x = 532 + Math.sin(t * Math.PI) * 108;
      const y = 42 + t * 676;
      return { ...item, x, y };
    });
  }, [algoArcItems]);

  const histogramBars = useMemo(() => {
    if (leaderboard.length === 0) return [];
    const scores = leaderboard.map((m) => m.cv_scores?.mean ?? m.primary_score);
    const minS = Math.min(...scores);
    const maxS = Math.max(...scores);
    const span = Math.max(1e-6, maxS - minS);
    return leaderboard.slice(0, 14).map((m) => {
      const val = m.cv_scores?.mean ?? m.primary_score;
      return {
        label: `${m.model_name}: ${formatScoreValue(val, results?.optimization_metric)}`,
        norm: 0.25 + 0.75 * ((val - minS) / span),
        id: m.id,
      };
    });
  }, [leaderboard, results?.optimization_metric]);

  const selectedHistIdx = Math.max(
    0,
    histogramBars.findIndex((b) => b.id === inspectedModel?.id)
  );

  const handlePipelineNodeClick = (id: PipelineNodeId) => {
    setActiveNode(id);
    if (id === "clean") {
      onBackToClean();
    } else if (id === "features") {
      setInspectorView("setup");
    } else if (id === "arena" || id === "winner") {
      if (id === "winner") setSelectedModelId(winner?.id ?? null);
      setInspectorView("model");
    } else if (id === "xai" && results) {
      onOpenResults("xai");
    }
  };

  return (
    <div
      className="flex min-h-screen w-full flex-col overflow-hidden bg-[#f6f1ee] text-[#2a313d] select-none xl:flex-row"
      style={{ fontFamily: "Arial, Helvetica, sans-serif", fontVariantNumeric: "tabular-nums" }}
    >
      {/* LEFT-CENTER WORKBOOK PIPELINE ARENA */}
      <div className="flex flex-1 flex-col overflow-x-auto px-5 py-5 lg:px-7">
        {/* Top Workbook Header Strip */}
        <div className="flex flex-wrap items-center justify-between gap-4 border border-[#d6dce5] bg-white px-5 py-3">
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={onBackToClean}
              className="font-arial-bold inline-flex items-center gap-1.5 border border-[#cfd5e0] bg-[#faf7f5] px-3 py-1.5 text-[11.5px] text-[#2a313d] transition hover:border-[#94a0b8] hover:bg-[#e6c4be]/30"
            >
              <ArrowLeft className="h-3.5 w-3.5 text-[#4e6778]" />
              Back to Preparation Sheet
            </button>

            <div className="flex items-baseline gap-2.5">
              <h1 className="font-arial-rounded text-[21px] leading-none text-[#4c5b6e]">
                Algorithm Evaluation Arena
              </h1>
              <span className="bg-[#e6c4be] px-2 py-0.5 text-[10.5px] font-bold uppercase text-[#2a313d]">
                {resolvedTaskGroup.replace(/_/g, " ")}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {isRunning && (
              <span className="font-arial-bold inline-flex items-center gap-2 border border-[#d5b3ad] bg-[#faf2f0] px-3 py-1.5 text-[11.5px] text-[#4e6778]">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-[#4e6778]" />
                {experimentStatus?.current_stage || "Running exhaustive sweep..."} (
                {experimentStatus?.progress ?? 5}%)
              </span>
            )}
            <button
              type="button"
              disabled={isRunning}
              onClick={() => void triggerEvaluation()}
              className="font-arial-bold inline-flex items-center gap-1.5 bg-[#4e6778] px-4 py-1.5 text-[12px] text-white transition hover:bg-[#3c5261] disabled:opacity-50"
            >
              <Play className="h-3 w-3" />
              Re-Test All
            </button>
          </div>
        </div>

        {/* Animated Workbook Graph Card */}
        <div className="relative mx-auto my-4 h-[740px] w-full min-w-[900px] max-w-[1060px] border border-[#d6dce5] bg-white">
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            preserveAspectRatio="none"
            className="pointer-events-none absolute inset-0 h-full w-full"
          >
            {/* Compute Unit -> 5 Pipeline Nodes */}
            {midNodes.map((node) => {
              const isHighlighted = activeNode === node.id || node.id === "arena";
              const d = `M ${machineCenter.x + 102} ${machineCenter.y} C 232 ${machineCenter.y}, 238 ${node.y}, 270 ${node.y}`;
              return (
                <g key={node.id}>
                  <path
                    d={d}
                    fill="none"
                    stroke={isHighlighted ? "#94a0b8" : "#dce0e8"}
                    strokeWidth={isHighlighted ? "2.0" : "1.2"}
                  />
                  {isHighlighted && (
                    <path
                      d={d}
                      fill="none"
                      stroke="#4e6778"
                      strokeWidth="2.2"
                      strokeLinecap="round"
                      className="hub-filament"
                    />
                  )}
                </g>
              );
            })}

            {/* Arena Hub -> Uniformly Spaced Algorithm Fan-Out */}
            {leafCoords.map((leaf) => {
              const isSelected =
                inspectedModel?.id === leaf.id || (leaf.isWinner && !selectedModelId);
              const d = `M 442 380 C 488 380, ${leaf.x - 56} ${leaf.y}, ${leaf.x - 8} ${leaf.y}`;
              return (
                <g key={leaf.id}>
                  <path
                    d={d}
                    fill="none"
                    stroke={
                      leaf.isWinner
                        ? "#10b981"
                        : isSelected
                        ? "#4e6778"
                        : "#cfd6e2"
                    }
                    strokeWidth={leaf.isWinner || isSelected ? "2.2" : "1.2"}
                  />
                  {(isRunning || leaf.isWinner || isSelected) && (
                    <path
                      d={d}
                      fill="none"
                      stroke={leaf.isWinner ? "#059669" : "#4e6778"}
                      strokeWidth={leaf.isWinner ? "2.4" : "1.6"}
                      strokeLinecap="round"
                      className={leaf.isWinner ? "hub-filament-winner" : "hub-filament"}
                    />
                  )}
                  <circle
                    cx={leaf.x - 8}
                    cy={leaf.y}
                    r={leaf.isWinner ? 3.5 : 2.3}
                    fill={leaf.isWinner ? "#059669" : "#94a0b8"}
                  />
                </g>
              );
            })}
          </svg>

          {/* LEFT HERO: MULTI-PROCESS COMPUTE UNIT */}
          <div
            className="absolute -translate-x-1/2 -translate-y-1/2"
            style={{
              left: `${(machineCenter.x / svgW) * 100}%`,
              top: `${(machineCenter.y / svgH) * 100}%`,
              width: "208px",
            }}
          >
            <MachineProcessRack
              filename={filename}
              nRows={nRows}
              nCols={nCols}
              qualityScore={qualityScore}
              grade={qr.grade}
              isRunning={isRunning}
              hasResults={results !== null}
              progress={experimentStatus?.progress ?? 0}
            />
          </div>

          {/* MIDDLE COLUMN: 5 WORKBOOK STAGE CARDS */}
          {midNodes.map((node) => {
            const isHighlighted =
              node.id === activeNode || (activeNode === "arena" && node.id === "arena");
            return (
              <button
                key={node.id}
                type="button"
                onClick={() => handlePipelineNodeClick(node.id)}
                className={`absolute -translate-y-1/2 overflow-hidden border text-left transition-all ${
                  isHighlighted
                    ? "border-[#4e6778] bg-white ring-2 ring-[#94a0b8]/35"
                    : "border-[#d6dce5] bg-white hover:border-[#94a0b8]"
                }`}
                style={{
                  left: "25.5%",
                  top: `${(node.y / svgH) * 100}%`,
                  width: "16.4%",
                }}
              >
                <div
                  className={`font-arial-bold px-3 py-1 text-[9.5px] uppercase tracking-wider ${
                    isHighlighted
                      ? "bg-[#4e6778] text-white"
                      : "bg-[#e6c4be] text-[#2a313d]"
                  }`}
                >
                  {node.step}
                </div>
                <div className="px-3 py-2">
                  <p className="font-arial-bold truncate text-[12.5px] text-[#2a313d]">
                    {node.title}
                  </p>
                  <p className="mt-0.5 truncate text-[10.5px] text-[#6d7787]">{node.sub}</p>
                </div>
              </button>
            );
          })}

          {/* UNIFORMLY SPACED CRESCENT FAN-OUT: ALL TESTED ALGORITHMS */}
          {leafCoords.map((leaf, idx) => {
            const selected =
              inspectedModel?.id === leaf.id ||
              (leaf.isWinner && !selectedModelId && results !== null);
            return (
              <button
                key={leaf.id}
                type="button"
                onClick={() => {
                  if (leaf.model) {
                    setSelectedModelId(leaf.model.id);
                    setActiveNode("winner");
                    setInspectorView("model");
                  }
                }}
                className={`hub-leaf-enter absolute flex items-center justify-between gap-3 border px-3 py-1.5 text-left transition ${
                  leaf.isWinner
                    ? "border-emerald-500 bg-emerald-50 shadow-sm"
                    : selected
                    ? "border-[#4e6778] bg-[#f4f6f9]"
                    : "border-[#d6dce5] bg-white hover:border-[#94a0b8]"
                }`}
                style={{
                  left: `${(leaf.x / svgW) * 100}%`,
                  top: `${(leaf.y / svgH) * 100}%`,
                  animationDelay: `${idx * 40}ms`,
                  width: "300px",
                }}
              >
                <div className="flex min-w-0 items-center gap-1.5">
                  <span
                    className={`font-arial-bold truncate text-[12px] ${
                      leaf.isWinner
                        ? "text-emerald-900"
                        : selected
                        ? "text-[#2a313d]"
                        : "text-[#333c4a]"
                    }`}
                  >
                    {leaf.name}
                  </span>
                  {leaf.isWinner && <Trophy className="h-3 w-3 shrink-0 text-emerald-700" />}
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <span
                    className={`font-arial-bold px-1.5 py-0.5 text-[11px] ${
                      leaf.isWinner
                        ? "bg-emerald-100 text-emerald-900"
                        : "bg-[#f3f0ee] text-[#3a4250]"
                    }`}
                  >
                    {leaf.formattedScore}
                  </span>
                  <MiniScoreBars tier={leaf.tier} />
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* RIGHT WORKBOOK DETAIL INSPECTOR */}
      <aside className="m-4 flex shrink-0 flex-col border border-[#d6dce5] bg-white xl:my-5 xl:ml-0 xl:mr-5 xl:w-[410px]">
        <div className="font-arial-bold flex items-center justify-between bg-[#94a0b8] px-4 py-2 text-white">
          <span className="text-[11.5px] uppercase tracking-wider">
            {inspectorView === "setup"
              ? "TUNING & FEATURE SETUP"
              : inspectedModel?.is_winner
              ? "WINNING ALGORITHM SUMMARY"
              : "ALGORITHM INSPECTOR"}
          </span>

          <div className="flex gap-1 bg-white/20 p-0.5 text-[10.5px]">
            <button
              type="button"
              onClick={() => setInspectorView("model")}
              className={`px-2 py-0.5 transition ${
                inspectorView === "model" ? "bg-white text-[#2a313d]" : "text-white"
              }`}
            >
              Model
            </button>
            <button
              type="button"
              onClick={() => setInspectorView("setup")}
              className={`px-2 py-0.5 transition ${
                inspectorView === "setup" ? "bg-white text-[#2a313d]" : "text-white"
              }`}
            >
              Tuning &amp; FE
            </button>
          </div>
        </div>

        <div className="flex flex-1 flex-col justify-between p-5">
          {inspectorView === "model" ? (
            <div className="space-y-4">
              <div>
                <h2 className="font-arial-rounded text-[24px] leading-tight text-[#4c5b6e]">
                  {inspectedModel
                    ? inspectedModel.model_name
                    : isRunning
                    ? "Evaluating Models..."
                    : filename}
                </h2>

                <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                  <span
                    className={`font-arial-bold inline-flex items-center gap-1 px-2.5 py-0.5 text-[11px] ${
                      inspectedModel?.is_winner
                        ? "bg-emerald-100 text-emerald-800"
                        : isRunning
                        ? "bg-[#e6c4be] text-[#2a313d]"
                        : "bg-[#f1eff2] text-[#4e5d70]"
                    }`}
                  >
                    <Check className="h-3 w-3" strokeWidth={2.5} />
                    {inspectedModel?.is_winner
                      ? "Rank #1 Winner"
                      : inspectedModel
                      ? inspectedModel.family
                      : isRunning
                      ? `${experimentStatus?.progress ?? 0}% Running`
                      : "Ready"}
                  </span>

                  <span className="text-[11px] text-[#6d7787]">
                    Metric: {results?.optimization_metric || "Auto"}
                  </span>
                </div>

                <p className="mt-2.5 text-[12px] leading-relaxed text-[#4e5766]">
                  {inspectedModel
                    ? `Ranked #${
                        leaderboard.findIndex((m) => m.id === inspectedModel.id) + 1
                      } of ${leaderboard.length} evaluated algorithms across ${cvFolds}-fold cross-validation.`
                    : experimentStatus?.current_stage ||
                      "Running leakage-safe CV training across all compatible algorithms."}
                </p>
              </div>

              {/* Recessed Workbook Score Box */}
              <div className="border border-[#e2e6ed] bg-[#faf8f6] p-4">
                <div className="flex items-center justify-between border-b border-[#eceef2] pb-2">
                  <span className="font-arial-bold text-[11px] uppercase text-[#5a6372]">
                    {inspectedModel ? "CROSS-VALIDATED SCORE" : "SWEEP PROGRESS"}
                  </span>
                  <span className="font-arial-bold bg-[#e6c4be] px-2 py-0.5 text-[10px] text-[#2a313d]">
                    {inspectedModel?.tuned ? "Optuna Tuned" : "CV Mean"}
                  </span>
                </div>

                <div className="mt-3 flex items-end justify-between gap-3">
                  <div>
                    <span className="font-arial-rounded text-[34px] leading-none text-[#4e5d70]">
                      {inspectedModel
                        ? formatScoreValue(
                            inspectedModel.cv_scores?.mean ?? inspectedModel.primary_score,
                            results?.optimization_metric
                          )
                        : `${experimentStatus?.progress ?? 0}%`}
                    </span>
                    <p className="mt-1.5 text-[11px] text-[#6d7787]">
                      {inspectedModel?.cv_scores
                        ? `± ${inspectedModel.cv_scores.std.toFixed(3)} std (${inspectedModel.cv_scores.folds.length} folds)`
                        : isRunning
                        ? "Evaluating live..."
                        : "Awaiting run"}
                    </p>
                  </div>

                  <DotMatrixHistogram scores={histogramBars} selectedIdx={selectedHistIdx} />
                </div>
              </div>

              {/* 2x2 Spreadsheet KPI Table */}
              <div className="grid grid-cols-2 gap-2.5">
                <div className="border border-[#dce0e8] bg-white p-3">
                  <div className="flex items-center justify-between">
                    <span className="font-arial-rounded text-[20px] text-[#4e5d70]">
                      {leaderboard.length || algoArcItems.length}
                    </span>
                    <Cpu className="h-4 w-4 text-[#94a0b8]" />
                  </div>
                  <p className="mt-1 text-[11px] text-[#6d7787]">Algorithms Tested</p>
                </div>

                <div className="border border-[#dce0e8] bg-white p-3">
                  <div className="flex items-center justify-between">
                    <span className="font-arial-rounded text-[20px] text-[#4e5d70]">
                      {inspectedModel ? `${inspectedModel.train_time_sec}s` : "—"}
                    </span>
                    <Clock className="h-4 w-4 text-[#94a0b8]" />
                  </div>
                  <p className="mt-1 text-[11px] text-[#6d7787]">Train Duration</p>
                </div>

                <div className="border border-[#dce0e8] bg-white p-3">
                  <div className="flex items-center justify-between">
                    <span className="font-arial-rounded text-[20px] text-[#4e5d70]">
                      {Math.round(qualityScore)}%
                    </span>
                    <ShieldCheck className="h-4 w-4 text-emerald-700" />
                  </div>
                  <p className="mt-1 text-[11px] text-[#6d7787]">Quality ({qr.grade})</p>
                </div>

                <div className="border border-[#dce0e8] bg-white p-3">
                  <div className="flex items-center justify-between">
                    <span className="font-arial-rounded text-[20px] text-[#4e5d70]">
                      {results?.summary?.feature_columns?.length ?? activeFeatureCount}
                    </span>
                    <Layers className="h-4 w-4 text-[#94a0b8]" />
                  </div>
                  <p className="mt-1 text-[11px] text-[#6d7787]">Features Used</p>
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-4 text-[12px]">
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setFeMode("auto")}
                  className={`border p-3 text-left transition ${
                    feMode === "auto"
                      ? "border-[#4e6778] bg-[#e6c4be]/35"
                      : "border-[#d6dce5] bg-white"
                  }`}
                >
                  <p className="font-arial-bold text-[#2a313d]">1. Auto FE</p>
                  <p className="mt-0.5 text-[10.5px] text-[#6d7787]">In-fold optimal</p>
                </button>
                <button
                  type="button"
                  onClick={() => setFeMode("hitl")}
                  className={`border p-3 text-left transition ${
                    feMode === "hitl"
                      ? "border-[#4e6778] bg-[#e6c4be]/35"
                      : "border-[#d6dce5] bg-white"
                  }`}
                >
                  <p className="font-arial-bold text-[#2a313d]">2. HITL FE</p>
                  <p className="mt-0.5 text-[10.5px] text-[#6d7787]">Custom transforms</p>
                </button>
              </div>

              <div>
                <label className="font-arial-bold text-[10.5px] uppercase tracking-wider text-[#5a6372]">
                  Selection Engine Mode
                </label>
                <select
                  value={selectionMode}
                  onChange={(e) => setSelectionMode(e.target.value as SelectionMode)}
                  className="font-arial-bold mt-1 w-full border border-[#cfd5e0] bg-white px-3 py-2 text-[#2a313d]"
                >
                  <option value="exhaustive">Exhaustive (Test All Algorithms)</option>
                  <option value="hybrid">Hybrid (Meta-Filter + Compare)</option>
                  <option value="intelligent">Intelligent (Fast Top Picks)</option>
                </select>
              </div>

              {feMode === "hitl" && (
                <div className="space-y-2 border border-[#d6dce5] bg-[#faf8f6] p-3">
                  <label className="font-arial-bold flex items-center gap-2 text-[#2a313d]">
                    <input
                      type="checkbox"
                      checked={usePoly}
                      onChange={(e) => setUsePoly(e.target.checked)}
                      className="accent-[#4e6778]"
                    />
                    Polynomial degree-2 features
                  </label>
                  <label className="font-arial-bold flex items-center gap-2 text-[#2a313d]">
                    <input
                      type="checkbox"
                      checked={handleImbalance}
                      onChange={(e) => setHandleImbalance(e.target.checked)}
                      className="accent-[#4e6778]"
                    />
                    SMOTE / class weights inside CV
                  </label>
                  <label className="font-arial-bold flex items-center gap-2 text-[#2a313d]">
                    <input
                      type="checkbox"
                      checked={clipOutliers}
                      onChange={(e) => setClipOutliers(e.target.checked)}
                      className="accent-[#4e6778]"
                    />
                    IQR outlier clipping inside CV
                  </label>
                  <select
                    value={scalerType}
                    onChange={(e) => setScalerType(e.target.value as ScalerType)}
                    className="font-arial-bold w-full border border-[#cfd5e0] bg-white px-2.5 py-1.5 text-[#2a313d]"
                  >
                    <option value="auto">Scaler: Auto</option>
                    <option value="standard">Scaler: Standard</option>
                    <option value="robust">Scaler: Robust</option>
                    <option value="minmax">Scaler: MinMax</option>
                  </select>
                </div>
              )}

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="font-arial-bold text-[10.5px] uppercase tracking-wider text-[#5a6372]">
                    CV Folds
                  </label>
                  <select
                    value={cvFolds}
                    onChange={(e) => setCvFolds(Number(e.target.value))}
                    className="font-arial-bold mt-1 w-full border border-[#cfd5e0] bg-white px-2.5 py-1.5 text-[#2a313d]"
                  >
                    <option value={3}>3 Folds</option>
                    <option value={5}>5 Folds</option>
                  </select>
                </div>
                <div className="flex items-end">
                  <label className="font-arial-bold flex items-center gap-2 pb-1.5 text-[#2a313d]">
                    <input
                      type="checkbox"
                      checked={enableTuning}
                      onChange={(e) => setEnableTuning(e.target.checked)}
                      className="accent-[#4e6778]"
                    />
                    Optuna Tuning
                  </label>
                </div>
              </div>

              <button
                type="button"
                disabled={isRunning}
                onClick={() => {
                  setInspectorView("model");
                  void triggerEvaluation(selectionMode);
                }}
                className="font-arial-bold flex w-full items-center justify-center gap-2 bg-[#4e6778] px-4 py-2.5 text-white transition hover:bg-[#3c5261] disabled:opacity-50"
              >
                <Sliders className="h-4 w-4" />
                Re-Run Benchmark Sweep
              </button>
            </div>
          )}

          {/* Bottom Workbook Action Row */}
          <div className="mt-5 grid grid-cols-2 gap-2.5 border-t border-[#e5e8ee] pt-4">
            <button
              type="button"
              disabled={!results}
              onClick={() => onOpenResults("leaderboard")}
              className="font-arial-bold inline-flex items-center justify-center gap-1.5 border border-[#cfd5e0] bg-[#faf7f5] px-3 py-2.5 text-[12px] text-[#2a313d] transition hover:border-[#94a0b8] disabled:opacity-40"
            >
              <Database className="h-3.5 w-3.5 text-[#4e6778]" />
              Leaderboard
            </button>
            <button
              type="button"
              disabled={!results}
              onClick={() => onOpenResults("xai")}
              className="font-arial-bold inline-flex items-center justify-center gap-1.5 bg-[#4e6778] px-3 py-2.5 text-[12px] text-white transition hover:bg-[#3c5261] disabled:opacity-40"
            >
              XAI &amp; Deploy
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </aside>
    </div>
  );
}
