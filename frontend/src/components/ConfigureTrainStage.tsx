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
import bg2 from "../assets/Background2.png";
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
      ? ["bg-emerald-400", "bg-emerald-400", "bg-emerald-400"]
      : tier === "mid"
      ? ["bg-amber-400", "bg-amber-400", "bg-white/15"]
      : tier === "low"
      ? ["bg-rose-400", "bg-white/15", "bg-white/15"]
      : ["bg-[#ff5a26]/80 animate-pulse", "bg-white/15", "bg-white/10"];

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
                      ? "bg-white/[0.07]"
                      : active
                      ? "bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.9)]"
                      : "bg-[#ff5a26]/80"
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

/** Mechanical multi-process machine rack replacing the generic orb. */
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
    { label: "SPLIT & PREPROC", done: !isRunning || progress >= 20, pct: isRunning ? Math.min(100, progress * 3) : 100 },
    { label: "CV BENCHMARK", done: hasResults, pct: hasResults ? 100 : isRunning ? Math.max(15, progress) : 0 },
    { label: "OPTUNA TUNING", done: hasResults, pct: hasResults ? 100 : isRunning && progress >= 70 ? progress : 12 },
  ];

  return (
    <div className="hw3-card rounded-[14px] p-2.5 text-left">
      <div className="hw3-screen rounded-[9px] p-3 text-white">
        {/* Rack Header */}
        <div className="flex items-center justify-between border-b border-white/10 pb-2">
          <span className="text-[9.5px] font-bold uppercase tracking-widest text-slate-400">
            Compute Unit
          </span>
          <span
            className={`h-2 w-2 rounded-full ${
              isRunning
                ? "animate-ping bg-[#ff5a26]"
                : hasResults
                ? "bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.9)]"
                : "bg-[#ff5a26]"
            }`}
          />
        </div>

        {/* Dataset Label */}
        <div className="mt-2">
          <p className="truncate text-[13.5px] font-bold leading-tight text-white">{filename}</p>
          <p className="mt-0.5 text-[11px] italic text-slate-400">
            {nRows.toLocaleString()} rows × {nCols} cols
          </p>
        </div>

        {/* Multi-Process Hardware Channels */}
        <div className="mt-3 space-y-2">
          {processes.map((proc) => (
            <div key={proc.label} className="space-y-1">
              <div className="flex items-center justify-between text-[9.5px]">
                <span className="font-semibold tracking-wider text-slate-300">{proc.label}</span>
                <span
                  className={`font-bold ${
                    proc.done
                      ? "text-emerald-400"
                      : isRunning
                      ? "text-[#ff8862]"
                      : "text-slate-500"
                  }`}
                >
                  {proc.done ? "OK" : isRunning ? "BUSY" : "IDLE"}
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-sm bg-white/10">
                <div
                  className={`h-full transition-all duration-500 ${
                    proc.done
                      ? "bg-emerald-400"
                      : isRunning
                      ? "animate-pulse bg-[#ff5a26]"
                      : "bg-slate-600"
                  }`}
                  style={{ width: `${proc.pct}%` }}
                />
              </div>
            </div>
          ))}
        </div>

        {/* Quality Footer + Machined Vent Dots */}
        <div className="mt-3 flex items-center justify-between border-t border-white/10 pt-2">
          <div className="text-[11px]">
            <span className="font-bold text-[#ff7a48]">{Math.round(qualityScore)}%</span>{" "}
            <span className="italic text-slate-400">({grade})</span>
          </div>
          <div className="flex gap-1">
            {[...Array(4)].map((_, i) => (
              <span key={i} className="h-1.5 w-1.5 rounded-full bg-white/20" />
            ))}
          </div>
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

  // Display CV mean consistently when present so ranks align visually #1..#N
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

  // Unified SVG Canvas (1060 x 760): Machine Unit -> 5 Process Nodes -> Uniformly Spaced Crescent Leaves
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
      step: "Stage 01",
      title: hasCleanedVersion ? "Data Cleaned" : "Data Prepared",
      sub: `${cleaningPlan.drop_columns.length} cols dropped`,
    },
    {
      id: "features",
      y: 253,
      step: "Stage 02",
      title: feMode === "auto" ? "Auto Features" : "Custom Features",
      sub: `${activeFeatureCount} active fields`,
    },
    {
      id: "arena",
      y: 380,
      step: "Stage 03",
      title: `${algoArcItems.length} Algorithms`,
      sub: results ? "Scored & ranked" : isRunning ? "Sweeping..." : "Ready",
    },
    {
      id: "winner",
      y: 507,
      step: "Stage 04",
      title: winner ? winner.model_name : "Selecting Best",
      sub: winner
        ? `${formatScoreValue(winner.cv_scores?.mean ?? winner.primary_score, results?.optimization_metric)} CV score`
        : "Evaluating",
    },
    {
      id: "xai",
      y: 634,
      step: "Stage 05",
      title: "XAI & Export",
      sub: results ? "Ready to deploy" : "Pending winner",
    },
  ];

  // Uniform vertical spacing (`y` never compresses top/bottom pairs) + gentle bow in `x`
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
    <div className="font-excel relative flex min-h-screen w-full flex-col overflow-hidden bg-[#2b2e34] text-slate-100 select-none xl:flex-row">
      {/* Shared Graphite Technical Grid Backdrop */}
      <div className="pointer-events-none fixed inset-0 z-0 overflow-hidden">
        <img
          src={bg2}
          alt=""
          aria-hidden="true"
          className="h-full w-full object-cover opacity-20 blur-[2px] saturate-75"
        />
        <div
          className="absolute inset-0"
          style={{
            backgroundColor: "rgba(38, 41, 48, 0.80)",
            backgroundImage:
              "linear-gradient(to right, rgba(255,255,255,0.035) 1px, transparent 1px), linear-gradient(to bottom, rgba(255,255,255,0.035) 1px, transparent 1px)",
            backgroundSize: "26px 26px",
          }}
        />
      </div>

      {/* LEFT-CENTER ANIMATED HARDWARE PIPELINE FAN-OUT STAGE */}
      <div className="relative z-10 flex flex-1 flex-col overflow-x-auto px-5 py-5 lg:px-7">
        {/* Top Control Header */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={onBackToClean}
              className="hw3-card inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-[12px] font-bold text-[#14171c] transition hover:brightness-105"
            >
              <ArrowLeft className="h-3.5 w-3.5 text-[#ff5a26]" />
              Back to Preview &amp; Clean
            </button>

            <div className="flex items-baseline gap-2.5">
              <h1 className="text-[19px] font-bold tracking-tight text-white">
                Algorithm Evaluation Arena
              </h1>
              <span className="text-[12px] italic text-slate-400">
                {resolvedTaskGroup.replace(/_/g, " ")}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {isRunning && (
              <span className="inline-flex items-center gap-2 rounded-lg border border-[#ff5a26]/50 bg-[#ff5a26]/15 px-3.5 py-1.5 text-[12px] font-semibold text-[#ffad92]">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-[#ff5a26]" />
                {experimentStatus?.current_stage || "Running exhaustive sweep..."} (
                {experimentStatus?.progress ?? 5}%)
              </span>
            )}
            <button
              type="button"
              disabled={isRunning}
              onClick={() => void triggerEvaluation()}
              className="hw3-orange-cta inline-flex items-center gap-1.5 rounded-lg px-4 py-1.5 text-[12px] font-bold text-white transition disabled:opacity-50"
            >
              <Play className="h-3 w-3" />
              Re-Test All
            </button>
          </div>
        </div>

        {/* Spacious Geometry Canvas (1060 x 760) */}
        <div className="relative mx-auto my-auto h-[740px] w-full min-w-[900px] max-w-[1060px]">
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            preserveAspectRatio="none"
            className="pointer-events-none absolute inset-0 h-full w-full"
          >
            <defs>
              <filter id="orangeTraceGlow" x="-30%" y="-30%" width="160%" height="160%">
                <feGaussianBlur stdDeviation="3" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>

            {/* Machine Unit -> 5 Pipeline Nodes */}
            {midNodes.map((node) => {
              const isHighlighted = activeNode === node.id || node.id === "arena";
              const d = `M ${machineCenter.x + 102} ${machineCenter.y} C 232 ${machineCenter.y}, 238 ${node.y}, 270 ${node.y}`;
              return (
                <g key={node.id}>
                  <path
                    d={d}
                    fill="none"
                    stroke={isHighlighted ? "rgba(255, 90, 38, 0.58)" : "rgba(255, 255, 255, 0.14)"}
                    strokeWidth={isHighlighted ? "1.8" : "1.15"}
                  />
                  {isHighlighted && (
                    <path
                      d={d}
                      fill="none"
                      stroke="#ff7a48"
                      strokeWidth="2"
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
                        ? "rgba(52, 211, 153, 0.85)"
                        : isSelected
                        ? "rgba(255, 90, 38, 0.85)"
                        : "rgba(255, 255, 255, 0.18)"
                    }
                    strokeWidth={leaf.isWinner || isSelected ? "2.1" : "1.2"}
                    filter={leaf.isWinner || isSelected ? "url(#orangeTraceGlow)" : undefined}
                  />
                  {(isRunning || leaf.isWinner || isSelected) && (
                    <path
                      d={d}
                      fill="none"
                      stroke={leaf.isWinner ? "#6ee7b7" : "#ff7a48"}
                      strokeWidth={leaf.isWinner ? "2.3" : "1.6"}
                      strokeLinecap="round"
                      className={leaf.isWinner ? "hub-filament-winner" : "hub-filament"}
                    />
                  )}
                  <circle
                    cx={leaf.x - 8}
                    cy={leaf.y}
                    r={leaf.isWinner ? 3.5 : 2.3}
                    fill={leaf.isWinner ? "#34d399" : "#ff5a26"}
                  />
                </g>
              );
            })}
          </svg>

          {/* LEFT HERO: MULTI-PROCESS HARDWARE MACHINE RACK */}
          <div
            className="absolute -translate-x-1/2 -translate-y-1/2"
            style={{
              left: `${(machineCenter.x / svgW) * 100}%`,
              top: `${(machineCenter.y / svgH) * 100}%`,
              width: "210px",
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

          {/* MIDDLE COLUMN: 5 PIPELINE STAGE NODES */}
          {midNodes.map((node) => {
            const isHighlighted = node.id === activeNode || (activeNode === "arena" && node.id === "arena");
            return (
              <button
                key={node.id}
                type="button"
                onClick={() => handlePipelineNodeClick(node.id)}
                className={`absolute -translate-y-1/2 rounded-xl px-4 py-2.5 text-left transition-all ${
                  isHighlighted
                    ? "hw3-screen border-[#ff5a26]/80 ring-1 ring-[#ff5a26]/40 shadow-[0_0_24px_rgba(255,90,38,0.25)]"
                    : "hw3-card text-[#14171c] hover:brightness-105"
                }`}
                style={{
                  left: "25.5%",
                  top: `${(node.y / svgH) * 100}%`,
                  width: "16.4%",
                }}
              >
                <p
                  className={`text-[10px] italic leading-none ${
                    isHighlighted ? "text-[#ff8862]" : "text-[#5a616d]"
                  }`}
                >
                  {node.step}
                </p>
                <p
                  className={`mt-1 truncate text-[13.5px] font-bold leading-tight ${
                    isHighlighted ? "text-white" : "text-[#14171c]"
                  }`}
                >
                  {node.title}
                </p>
                <p
                  className={`mt-0.5 truncate text-[11px] italic ${
                    isHighlighted ? "text-slate-300" : "text-[#4f5662]"
                  }`}
                >
                  {node.sub}
                </p>
              </button>
            );
          })}

          {/* UNIFORMLY SPACED CRESCENT FAN-OUT: FULL ALGORITHM NAMES & CV SCORES */}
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
                className={`hub-leaf-enter absolute flex items-center justify-between gap-3 rounded-lg border px-3 py-1.5 text-left transition ${
                  leaf.isWinner
                    ? "border-emerald-400/75 bg-emerald-950/75 shadow-[0_0_18px_rgba(52,211,153,0.22)]"
                    : selected
                    ? "border-[#ff5a26]/85 bg-[#1b1f25] shadow-[0_0_16px_rgba(255,90,38,0.22)]"
                    : "border-white/12 bg-[#16191e]/90 hover:border-white/35"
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
                    className={`truncate text-[12px] font-bold ${
                      leaf.isWinner
                        ? "text-emerald-300"
                        : selected
                        ? "text-[#ff9c7a]"
                        : "text-white"
                    }`}
                  >
                    {leaf.name}
                  </span>
                  {leaf.isWinner && <Trophy className="h-3 w-3 shrink-0 text-emerald-300" />}
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  <span className="text-[11px] font-bold text-slate-200">
                    {leaf.formattedScore}
                  </span>
                  <MiniScoreBars tier={leaf.tier} />
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* RIGHT HARDWARE DETAIL INSPECTOR */}
      <aside className="relative z-20 m-4 shrink-0 xl:w-[415px]">
        <div className="hw3-card flex h-full flex-col rounded-[18px] p-3">
          <div className="inspector-blue-bg relative flex flex-1 flex-col justify-between overflow-hidden rounded-[12px] p-5 text-white">
            {/* Animated Deep Cobalt Blue Plumes Rising from Bottom */}
            <div className="pointer-events-none absolute inset-0 overflow-hidden">
              <div
                className="inspector-blue-plume-1 absolute -bottom-24 -left-16 h-80 w-96 rounded-full blur-3xl"
                style={{
                  background:
                    "radial-gradient(circle, rgba(37, 99, 255, 0.92) 0%, rgba(29, 78, 216, 0.55) 45%, transparent 72%)",
                }}
              />
              <div
                className="inspector-blue-plume-2 absolute -bottom-28 -right-12 h-72 w-80 rounded-full blur-3xl"
                style={{
                  background:
                    "radial-gradient(circle, rgba(59, 130, 246, 0.85) 0%, rgba(30, 64, 175, 0.48) 48%, transparent 75%)",
                }}
              />
            </div>

            <div className="relative z-10">
              {/* Header Context & View Toggle */}
              <div className="flex items-center justify-between gap-2 border-b border-white/10 pb-3">
                <div>
                  <p className="text-[10.5px] italic text-slate-400">Inspector</p>
                  <p className="text-[12px] font-bold text-[#ff7a48]">
                    {inspectorView === "setup"
                      ? "Feature Engineering & Sweep"
                      : inspectedModel?.is_winner
                      ? "Selected Winning Algorithm"
                      : inspectedModel
                      ? "Candidate Algorithm"
                      : "Running Evaluation"}
                  </p>
                </div>

                <div className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] p-0.5">
                  <button
                    type="button"
                    onClick={() => setInspectorView("model")}
                    className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition ${
                      inspectorView === "model"
                        ? "bg-[#ff5a26] text-white"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    Model
                  </button>
                  <button
                    type="button"
                    onClick={() => setInspectorView("setup")}
                    className={`rounded-md px-2.5 py-1 text-[11px] font-semibold transition ${
                      inspectorView === "setup"
                        ? "bg-[#ff5a26] text-white"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    Tuning &amp; FE
                  </button>
                </div>
              </div>

              {inspectorView === "model" ? (
                <div className="mt-5 space-y-5">
                  <div>
                    <h2 className="text-[26px] font-bold leading-tight tracking-[-0.02em] text-white">
                      {inspectedModel
                        ? inspectedModel.model_name
                        : isRunning
                        ? "Evaluating Models..."
                        : filename}
                    </h2>

                    <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-0.5 text-[11px] font-bold ${
                          inspectedModel?.is_winner
                            ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-300"
                            : isRunning
                            ? "border-[#ff5a26]/50 bg-[#ff5a26]/15 text-[#ff9c7a]"
                            : "border-white/15 bg-white/5 text-slate-300"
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

                      <span className="text-[11.5px] italic text-slate-400">
                        Metric: {results?.optimization_metric || "Auto"}
                      </span>
                    </div>

                    <p className="mt-3 text-[12.5px] italic leading-relaxed text-slate-300">
                      {inspectedModel
                        ? `Ranked #${
                            leaderboard.findIndex((m) => m.id === inspectedModel.id) + 1
                          } of ${leaderboard.length} evaluated algorithms across ${cvFolds}-fold cross-validation.`
                        : experimentStatus?.current_stage ||
                          "Running leakage-safe CV training across all compatible algorithms."}
                    </p>
                  </div>

                  {/* Recessed Score Spotlight */}
                  <div className="rounded-xl border border-white/15 bg-[#050918]/65 p-4 backdrop-blur-md">
                    <div className="flex items-center justify-between">
                      <span className="text-[11.5px] italic text-slate-400">
                        {inspectedModel ? "Cross-Validated Score" : "Sweep Progress"}
                      </span>
                      <span className="rounded bg-[#ff5a26]/15 px-2 py-0.5 text-[10.5px] font-bold text-[#ff8862]">
                        {inspectedModel?.tuned ? "Optuna Tuned" : "CV Mean"}
                      </span>
                    </div>

                    <div className="mt-3 flex items-end justify-between gap-3">
                      <div>
                        <span className="text-[36px] font-bold leading-none tracking-tight text-white">
                          {inspectedModel
                            ? formatScoreValue(
                                inspectedModel.cv_scores?.mean ?? inspectedModel.primary_score,
                                results?.optimization_metric
                              )
                            : `${experimentStatus?.progress ?? 0}%`}
                        </span>
                        <p className="mt-1.5 text-[11px] italic text-slate-400">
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

                  {/* 2x2 Crisp Stat Cards */}
                  <div className="grid grid-cols-2 gap-3">
                    <div className="rounded-lg border border-white/15 bg-[#050918]/55 p-3.5 backdrop-blur-md">
                      <div className="flex items-center justify-between">
                        <span className="text-[20px] font-bold text-white">
                          {leaderboard.length || algoArcItems.length}
                        </span>
                        <Cpu className="h-4 w-4 text-[#ff7a48]" />
                      </div>
                      <p className="mt-1 text-[11px] italic text-slate-300">Algorithms Tested</p>
                    </div>

                    <div className="rounded-lg border border-white/15 bg-[#050918]/55 p-3.5 backdrop-blur-md">
                      <div className="flex items-center justify-between">
                        <span className="text-[20px] font-bold text-white">
                          {inspectedModel ? `${inspectedModel.train_time_sec}s` : "—"}
                        </span>
                        <Clock className="h-4 w-4 text-[#ff7a48]" />
                      </div>
                      <p className="mt-1 text-[11px] italic text-slate-300">Train Duration</p>
                    </div>

                    <div className="rounded-lg border border-white/15 bg-[#050918]/55 p-3.5 backdrop-blur-md">
                      <div className="flex items-center justify-between">
                        <span className="text-[20px] font-bold text-white">
                          {Math.round(qualityScore)}%
                        </span>
                        <ShieldCheck className="h-4 w-4 text-emerald-400" />
                      </div>
                      <p className="mt-1 text-[11px] italic text-slate-300">
                        Quality ({qr.grade})
                      </p>
                    </div>

                    <div className="rounded-lg border border-white/15 bg-[#050918]/55 p-3.5 backdrop-blur-md">
                      <div className="flex items-center justify-between">
                        <span className="text-[20px] font-bold text-white">
                          {results?.summary?.feature_columns?.length ?? activeFeatureCount}
                        </span>
                        <Layers className="h-4 w-4 text-emerald-400" />
                      </div>
                      <p className="mt-1 text-[11px] italic text-slate-300">Features Used</p>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="mt-5 space-y-4 text-[12.5px]">
                  <div className="grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={() => setFeMode("auto")}
                      className={`rounded-lg border p-3 text-left transition ${
                        feMode === "auto"
                          ? "border-[#ff5a26] bg-[#ff5a26]/15"
                          : "border-white/10 bg-white/[0.03]"
                      }`}
                    >
                      <p className="font-bold text-white">1. Auto FE</p>
                      <p className="mt-0.5 text-[11px] italic text-slate-400">In-fold optimal</p>
                    </button>
                    <button
                      type="button"
                      onClick={() => setFeMode("hitl")}
                      className={`rounded-lg border p-3 text-left transition ${
                        feMode === "hitl"
                          ? "border-[#ff5a26] bg-[#ff5a26]/15"
                          : "border-white/10 bg-white/[0.03]"
                      }`}
                    >
                      <p className="font-bold text-white">2. HITL FE</p>
                      <p className="mt-0.5 text-[11px] italic text-slate-400">Custom transforms</p>
                    </button>
                  </div>

                  <div>
                    <label className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                      Selection Engine Mode
                    </label>
                    <select
                      value={selectionMode}
                      onChange={(e) => setSelectionMode(e.target.value as SelectionMode)}
                      className="mt-1 w-full rounded-lg border border-white/15 bg-black/50 px-3 py-2 font-semibold text-white"
                    >
                      <option value="exhaustive">Exhaustive (Test All Algorithms)</option>
                      <option value="hybrid">Hybrid (Meta-Filter + Compare)</option>
                      <option value="intelligent">Intelligent (Fast Top Picks)</option>
                    </select>
                  </div>

                  {feMode === "hitl" && (
                    <div className="space-y-2.5 rounded-lg border border-white/10 bg-black/30 p-3">
                      <label className="flex items-center gap-2 text-slate-200">
                        <input
                          type="checkbox"
                          checked={usePoly}
                          onChange={(e) => setUsePoly(e.target.checked)}
                          className="accent-[#ff5a26]"
                        />
                        Polynomial degree-2 features
                      </label>
                      <label className="flex items-center gap-2 text-slate-200">
                        <input
                          type="checkbox"
                          checked={handleImbalance}
                          onChange={(e) => setHandleImbalance(e.target.checked)}
                          className="accent-[#ff5a26]"
                        />
                        SMOTE / class weights inside CV
                      </label>
                      <label className="flex items-center gap-2 text-slate-200">
                        <input
                          type="checkbox"
                          checked={clipOutliers}
                          onChange={(e) => setClipOutliers(e.target.checked)}
                          className="accent-[#ff5a26]"
                        />
                        IQR outlier clipping inside CV
                      </label>
                      <select
                        value={scalerType}
                        onChange={(e) => setScalerType(e.target.value as ScalerType)}
                        className="w-full rounded-lg border border-white/15 bg-[#121417] px-2.5 py-1.5 font-semibold text-white"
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
                      <label className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                        CV Folds
                      </label>
                      <select
                        value={cvFolds}
                        onChange={(e) => setCvFolds(Number(e.target.value))}
                        className="mt-1 w-full rounded-lg border border-white/15 bg-black/50 px-2.5 py-1.5 font-semibold text-white"
                      >
                        <option value={3}>3 Folds</option>
                        <option value={5}>5 Folds</option>
                      </select>
                    </div>
                    <div className="flex items-end">
                      <label className="flex items-center gap-2 pb-1.5 text-slate-200">
                        <input
                          type="checkbox"
                          checked={enableTuning}
                          onChange={(e) => setEnableTuning(e.target.checked)}
                          className="accent-[#ff5a26]"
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
                    className="hw3-orange-cta flex w-full items-center justify-center gap-2 rounded-lg px-4 py-2.5 font-bold text-white disabled:opacity-50"
                  >
                    <Sliders className="h-4 w-4" />
                    Re-Run Benchmark Sweep
                  </button>
                </div>
              )}
            </div>

            {/* Bottom Navigation to Further Tasks */}
            <div className="relative z-10 mt-5 grid grid-cols-2 gap-2.5 border-t border-white/15 pt-4">
              <button
                type="button"
                disabled={!results}
                onClick={() => onOpenResults("leaderboard")}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-white/20 bg-[#060918]/65 px-3 py-2.5 text-[12px] font-bold text-white backdrop-blur-md transition hover:border-[#ff5a26]/70 hover:bg-[#060918]/85 disabled:opacity-40"
              >
                <Database className="h-3.5 w-3.5 text-[#ff7a48]" />
                Leaderboard
              </button>
              <button
                type="button"
                disabled={!results}
                onClick={() => onOpenResults("xai")}
                className="hw3-orange-cta inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-2.5 text-[12px] font-bold text-white transition disabled:opacity-40"
              >
                XAI &amp; Deploy
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      </aside>
    </div>
  );
}
