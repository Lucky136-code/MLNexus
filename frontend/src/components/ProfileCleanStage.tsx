import { useMemo, useState } from "react";
import { ArrowLeft, Loader2 } from "lucide-react";
import type {
  CleaningActionItem,
  CleaningPlanRequest,
  ColumnProfile,
  DatasetProfilePayload,
  OutlierStrategy,
  TaskType,
} from "../types/automl";

interface ProfileCleanStageProps {
  filename: string;
  nRows: number;
  nCols: number;
  qualityScore: number;
  preview: Record<string, unknown>[];
  profile: DatasetProfilePayload;
  cleaningPlan: CleaningPlanRequest;
  hasCleanedVersion: boolean;
  lastActions: CleaningActionItem[];
  targetCol: string;
  taskType: TaskType;
  onChangeTarget: (targetCol: string) => void;
  onChangeTaskType: (taskType: TaskType) => void;
  onUpdateCleaningPlan: (plan: CleaningPlanRequest) => void;
  onApplyCleaning: (plan: CleaningPlanRequest) => Promise<void>;
  onBackToUpload: () => void;
  onProceedToTrain: () => void;
  loading: boolean;
}

function isNumericCell(val: unknown): boolean {
  if (typeof val === "number") return !Number.isNaN(val);
  if (typeof val === "string" && val.trim() !== "") {
    return !Number.isNaN(Number(val));
  }
  return false;
}

interface DonutSlice {
  label: string;
  pct: number;
  color: string;
}

function PastelDonut({ slices }: { slices: DonutSlice[] }) {
  const radius = 40;
  const circumference = 2 * Math.PI * radius;
  const visible = slices.filter((s) => s.pct > 0);
  let cumulative = 0;

  return (
    <div className="flex flex-col items-center justify-center py-2">
      <svg width="118" height="118" viewBox="0 0 118 118" className="-rotate-90">
        <circle
          cx="59"
          cy="59"
          r={radius}
          fill="none"
          stroke="#f0ece9"
          strokeWidth="20"
        />
        {visible.map((s) => {
          const dash = (s.pct / 100) * circumference;
          const offset = -(cumulative / 100) * circumference;
          cumulative += s.pct;
          return (
            <circle
              key={s.label}
              cx="59"
              cy="59"
              r={radius}
              fill="none"
              stroke={s.color}
              strokeWidth="20"
              strokeDasharray={`${dash} ${circumference}`}
              strokeDashoffset={offset}
            />
          );
        })}
      </svg>

      <div className="mt-2 flex flex-wrap justify-center gap-x-3 gap-y-1 px-2 text-[10.5px] text-[#3a4250]">
        {slices.map((s) => (
          <span key={s.label} className="inline-flex items-center gap-1">
            <span
              className="inline-block h-2 w-2 rounded-sm"
              style={{ backgroundColor: s.color }}
            />
            <span className="font-arial-bold">{s.label}</span>
            <span>{s.pct}%</span>
          </span>
        ))}
      </div>
    </div>
  );
}

export function ProfileCleanStage({
  filename,
  nRows,
  nCols,
  qualityScore,
  preview,
  profile,
  cleaningPlan,
  hasCleanedVersion,
  lastActions,
  targetCol,
  taskType,
  onChangeTarget,
  onChangeTaskType,
  onUpdateCleaningPlan,
  onApplyCleaning,
  onBackToUpload,
  onProceedToTrain,
  loading,
}: ProfileCleanStageProps) {
  const [cleaningMode, setCleaningMode] = useState<"auto" | "hitl">("auto");
  const qr = profile.quality_report;
  const plan = cleaningPlan;

  const setPlan = (next: CleaningPlanRequest) => {
    onUpdateCleaningPlan(next);
  };

  const toggleColumn = (colName: string) => {
    setPlan({
      ...plan,
      drop_columns: plan.drop_columns.includes(colName)
        ? plan.drop_columns.filter((c) => c !== colName)
        : [...plan.drop_columns, colName],
    });
  };

  const cols =
    preview.length > 0 ? Object.keys(preview[0]) : profile.columns.map((c) => c.name);
  const displayRows = Math.max(30, preview.length);
  const activeFeatureCount = Math.max(
    0,
    profile.columns.filter((c) => !plan.drop_columns.includes(c.name) && c.name !== targetCol)
      .length
  );
  const primaryWarning = qr.imbalance_warning || qr.leakage_warnings[0] || null;
  const hasZeroFeatures = activeFeatureCount === 0;

  const totalColsSafe = Math.max(1, profile.columns.length);
  const numCount = profile.columns.filter((c) => c.inferred_type === "numeric").length;
  const catCount = profile.columns.filter((c) => c.inferred_type === "categorical").length;
  const flaggedCols = profile.columns.filter((c) => c.flags.length > 0).length;
  const healthyCols = Math.max(0, profile.columns.length - flaggedCols);

  const numPct = Math.round((numCount / totalColsSafe) * 100);
  const catPct = Math.round((catCount / totalColsSafe) * 100);
  const otherPct = Math.max(0, 100 - numPct - catPct);

  const missRounded = Math.min(100, Math.round(qr.missing_pct));
  const outlRounded = Math.min(100 - missRounded, Math.round(qr.outlier_pct));
  const cleanDataPct = Math.max(0, 100 - missRounded - outlRounded);

  const topIssueCols = useMemo(() => {
    return [...profile.columns]
      .sort((a, b) => b.missing_pct + b.outlier_pct - (a.missing_pct + a.outlier_pct))
      .slice(0, 6);
  }, [profile.columns]);

  const handleConfirmAndTest = async () => {
    if (hasZeroFeatures) return;
    const activePlan = cleaningMode === "auto" ? profile.suggested_cleaning : plan;
    if (!hasCleanedVersion || cleaningMode === "hitl") {
      await onApplyCleaning(activePlan);
    }
    onProceedToTrain();
  };

  const colMetaMap = useMemo(() => {
    const map = new Map<string, ColumnProfile>();
    profile.columns.forEach((c) => map.set(c.name, c));
    return map;
  }, [profile.columns]);

  const qCirc = 2 * Math.PI * 38;
  const qDash = (Math.max(0, Math.min(100, qualityScore)) / 100) * qCirc;

  return (
    <div
      className="min-h-screen w-full overflow-x-hidden bg-[#f6f1ee] px-4 py-5 text-[#2a313d] sm:px-6"
      style={{ fontFamily: "Arial, Helvetica, sans-serif", fontVariantNumeric: "tabular-nums" }}
    >
      <div className="mx-auto max-w-[1480px] space-y-3.5">
        {/* TOP ROW: WORKBOOK TITLE + 3-ROW KEY/VALUE SETUP TABLE (3) | 3-KPI BANNER (9) */}
        <div className="grid gap-3.5 lg:grid-cols-12">
          {/* Top-Left Title + Selector Matrix */}
          <div className="lg:col-span-3">
            <div className="mb-2 flex items-center justify-between px-1">
              <h1
                className="font-arial-rounded truncate text-[26px] leading-tight text-[#4c5b6e]"
                title={filename}
              >
                {filename}
              </h1>
              <button
                type="button"
                onClick={onBackToUpload}
                className="font-arial-bold ml-2 inline-flex shrink-0 items-center gap-1 text-[11px] text-[#5c6b80] hover:text-[#2a313d]"
              >
                <ArrowLeft className="h-3 w-3" />
                Upload
              </button>
            </div>

            <div className="overflow-hidden border border-[#d6dce5] bg-white">
              <table className="w-full border-collapse text-[11.5px]">
                <tbody>
                  <tr className="border-b border-[#e5e8ee]">
                    <td className="font-arial-bold w-[42%] bg-[#e6c4be] px-3 py-1.5 text-center uppercase text-[#2a313d]">
                      CLEANING
                    </td>
                    <td className="bg-white px-2 py-1">
                      <select
                        value={cleaningMode}
                        onChange={(e) => setCleaningMode(e.target.value as "auto" | "hitl")}
                        className="font-arial-bold w-full bg-transparent text-center text-[#2a313d] focus:outline-none"
                      >
                        <option value="auto">Auto Clean</option>
                        <option value="hitl">Custom (HITL)</option>
                      </select>
                    </td>
                  </tr>
                  <tr className="border-b border-[#e5e8ee]">
                    <td className="font-arial-bold bg-[#e6c4be] px-3 py-1.5 text-center uppercase text-[#2a313d]">
                      TARGET COL
                    </td>
                    <td className="bg-white px-2 py-1">
                      <select
                        value={targetCol}
                        onChange={(e) => onChangeTarget(e.target.value)}
                        className="font-arial-bold w-full bg-transparent text-center text-[#2a313d] focus:outline-none"
                      >
                        <option value="">None (Unsupervised)</option>
                        {profile.columns.map((c) => (
                          <option key={c.name} value={c.name}>
                            {c.name}
                          </option>
                        ))}
                      </select>
                    </td>
                  </tr>
                  <tr>
                    <td className="font-arial-bold bg-[#e6c4be] px-3 py-1.5 text-center uppercase text-[#2a313d]">
                      ML PROBLEM
                    </td>
                    <td className="bg-white px-2 py-1">
                      <select
                        value={taskType}
                        onChange={(e) => onChangeTaskType(e.target.value as TaskType)}
                        className="font-arial-bold w-full bg-transparent text-center text-[#2a313d] focus:outline-none"
                      >
                        <option value="auto">
                          Auto ({qr.recommended_task.replace(/_/g, " ")})
                        </option>
                        <option value="binary_classification">Binary Classif.</option>
                        <option value="multiclass_classification">Multiclass Classif.</option>
                        <option value="regression">Regression</option>
                        <option value="clustering">Clustering</option>
                        <option value="anomaly_detection">Anomaly Detect.</option>
                      </select>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          {/* Top-Right 3-Column KPI Strip */}
          <div className="flex flex-col justify-between border border-[#d6dce5] bg-white px-6 py-4 lg:col-span-9">
            <div className="grid flex-1 items-center gap-4 divide-y divide-[#eceef2] text-center sm:grid-cols-3 sm:divide-x sm:divide-y-0">
              <div className="py-1">
                <p className="font-arial-bold text-[11px] uppercase tracking-wider text-[#3a4250]">
                  DATASET DIMENSIONS
                </p>
                <p className="font-arial-rounded mt-2 text-[28px] leading-none text-[#4e5d70]">
                  {nRows.toLocaleString()} × {nCols}
                </p>
                <p className="mt-1.5 text-[11px] text-[#6d7787]">rows × columns</p>
              </div>

              <div className="py-1">
                <p className="font-arial-bold text-[11px] uppercase tracking-wider text-[#3a4250]">
                  QUALITY SCORE
                </p>
                <p className="font-arial-rounded mt-2 text-[28px] leading-none text-[#4e5d70]">
                  {qualityScore.toFixed(1)}%
                </p>
                <p className="mt-1.5 text-[11px] text-[#6d7787]">
                  Grade: {qr.grade}
                  {hasCleanedVersion ? " · Cleaned" : ""}
                </p>
              </div>

              <div className="py-1">
                <p className="font-arial-bold text-[11px] uppercase tracking-wider text-[#3a4250]">
                  ACTIVE FEATURES
                </p>
                <p className="font-arial-rounded mt-2 text-[28px] leading-none text-[#4e5d70]">
                  {activeFeatureCount} / {profile.columns.length}
                </p>
                <p className="mt-1.5 text-[11px] text-[#6d7787]">
                  {plan.drop_columns.length} excluded
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* OPTIONAL HITL CLEANING RULES STRIP */}
        {cleaningMode === "hitl" && (
          <div className="flex flex-wrap items-center justify-between gap-4 border border-[#d6dce5] bg-white px-4 py-2.5 text-[11.5px]">
            <div className="flex flex-wrap items-center gap-5">
              <span className="font-arial-bold bg-[#e6c4be] px-2.5 py-1 uppercase text-[#2a313d]">
                HITL RULES
              </span>
              <label className="font-arial-bold flex cursor-pointer items-center gap-1.5 text-[#333c4a]">
                <input
                  type="checkbox"
                  checked={plan.drop_duplicates}
                  onChange={(e) => setPlan({ ...plan, drop_duplicates: e.target.checked })}
                  className="h-3.5 w-3.5 accent-[#4e6778]"
                />
                Remove duplicates ({qr.duplicate_rows})
              </label>

              <label className="font-arial-bold flex cursor-pointer items-center gap-1.5 text-[#333c4a]">
                <input
                  type="checkbox"
                  checked={plan.drop_constant_columns}
                  onChange={(e) =>
                    setPlan({ ...plan, drop_constant_columns: e.target.checked })
                  }
                  className="h-3.5 w-3.5 accent-[#4e6778]"
                />
                Drop constants ({qr.constant_columns.length})
              </label>

              <label className="font-arial-bold flex cursor-pointer items-center gap-1.5 text-[#333c4a]">
                <input
                  type="checkbox"
                  checked={plan.coerce_numeric_strings}
                  onChange={(e) =>
                    setPlan({ ...plan, coerce_numeric_strings: e.target.checked })
                  }
                  className="h-3.5 w-3.5 accent-[#4e6778]"
                />
                Parse formatted numbers
              </label>

              <div className="flex items-center gap-1.5">
                <span className="font-arial-bold text-[#333c4a]">Outliers:</span>
                <select
                  value={plan.outlier_strategy}
                  onChange={(e) =>
                    setPlan({ ...plan, outlier_strategy: e.target.value as OutlierStrategy })
                  }
                  className="font-arial-bold border border-[#cfd5e0] bg-[#fafbfc] px-2 py-1 text-[#2a313d]"
                >
                  <option value="clip_iqr">Clip IQR</option>
                  <option value="remove_iqr">Remove IQR</option>
                  <option value="none">None</option>
                </select>
              </div>
            </div>

            <button
              type="button"
              disabled={loading}
              onClick={() => void onApplyCleaning(plan)}
              className="font-arial-bold bg-[#4e6778] px-4 py-1.5 text-white transition hover:bg-[#3c5261] disabled:opacity-50"
            >
              Apply Clean
            </button>
          </div>
        )}

        {/* MIDDLE ANALYTICS BAND: 4 PASTEL SPREADSHEET CARDS */}
        <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-12">
          {/* Card 1: Audit Summary Table */}
          <div className="flex flex-col border border-[#d6dce5] bg-white lg:col-span-3">
            <div className="font-arial-bold bg-[#94a0b8] px-3 py-1.5 text-center text-[11.5px] uppercase tracking-wider text-white">
              DATA AUDIT SUMMARY
            </div>
            <table className="w-full flex-1 border-collapse text-[11.5px]">
              <thead>
                <tr className="border-b border-[#e5e8ee] bg-[#e6c4be] text-[#2a313d]">
                  <th className="font-arial-bold px-3 py-1.5 text-left">Metric</th>
                  <th className="font-arial-bold px-3 py-1.5 text-right">Value</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#eef1f5]">
                <tr>
                  <td className="px-3 py-1.5">Valid Columns</td>
                  <td className="font-arial-bold px-3 py-1.5 text-right">{healthyCols}</td>
                </tr>
                <tr>
                  <td className="px-3 py-1.5">Flagged Columns</td>
                  <td className="font-arial-bold px-3 py-1.5 text-right">{flaggedCols}</td>
                </tr>
                <tr>
                  <td className="px-3 py-1.5">Missing Cells</td>
                  <td className="font-arial-bold px-3 py-1.5 text-right">{qr.missing_pct}%</td>
                </tr>
                <tr>
                  <td className="px-3 py-1.5">Outliers Detected</td>
                  <td className="font-arial-bold px-3 py-1.5 text-right">{qr.outlier_pct}%</td>
                </tr>
                <tr>
                  <td className="px-3 py-1.5">Duplicate Rows</td>
                  <td className="font-arial-bold px-3 py-1.5 text-right">{qr.duplicate_rows}</td>
                </tr>
                <tr className="bg-[#e6c4be]">
                  <td className="font-arial-bold px-3 py-1.5 uppercase">EXCLUDED</td>
                  <td className="font-arial-bold px-3 py-1.5 text-right">
                    {plan.drop_columns.length} cols
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          {/* Card 2: Column Defect Overview Horizontal Bars */}
          <div className="flex flex-col border border-[#d6dce5] bg-white lg:col-span-3">
            <div className="font-arial-bold bg-[#94a0b8] px-3 py-1.5 text-center text-[11.5px] uppercase tracking-wider text-white">
              COLUMN HEALTH OVERVIEW
            </div>
            <div className="flex flex-1 flex-col justify-between p-3 text-[10.5px]">
              <div className="mb-2 flex justify-center gap-4 text-[#4a5260]">
                <span className="inline-flex items-center gap-1">
                  <span className="h-2 w-2 bg-[#94a0b8]" /> Missing %
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-2 w-2 bg-[#e6c4be]" /> Outlier %
                </span>
              </div>

              <div className="space-y-2">
                {topIssueCols.map((c) => {
                  const mW = Math.min(100, Math.round(c.missing_pct));
                  const oW = Math.min(100, Math.round(c.outlier_pct));
                  return (
                    <div key={c.name} className="grid grid-cols-12 items-center gap-1.5">
                      <span
                        className="font-arial-bold col-span-5 truncate text-right text-[#3a4250]"
                        title={c.name}
                      >
                        {c.name}
                      </span>
                      <div className="col-span-7 space-y-0.5">
                        <div className="h-1.5 w-full bg-[#f1eff2]">
                          <div
                            className="h-full bg-[#94a0b8]"
                            style={{ width: `${Math.max(4, mW)}%` }}
                          />
                        </div>
                        <div className="h-1.5 w-full bg-[#f7efef]">
                          <div
                            className="h-full bg-[#e6c4be]"
                            style={{ width: `${Math.max(4, oW)}%` }}
                          />
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Card 3: Column Types Donut */}
          <div className="flex flex-col border border-[#d6dce5] bg-white lg:col-span-3">
            <div className="font-arial-bold bg-[#94a0b8] px-3 py-1.5 text-center text-[11.5px] uppercase tracking-wider text-white">
              COLUMN TYPES
            </div>
            <div className="flex flex-1 items-center justify-center">
              <PastelDonut
                slices={[
                  { label: "Numeric", pct: numPct, color: "#a8cbe8" },
                  { label: "Categorical", pct: catPct, color: "#4e6778" },
                  { label: "Other", pct: otherPct, color: "#e4d4ea" },
                ]}
              />
            </div>
          </div>

          {/* Card 4: Data Cleanliness Breakdown Donut */}
          <div className="flex flex-col border border-[#d6dce5] bg-white lg:col-span-3">
            <div className="font-arial-bold bg-[#94a0b8] px-3 py-1.5 text-center text-[11.5px] uppercase tracking-wider text-white">
              QUALITY BREAKDOWN
            </div>
            <div className="flex flex-1 items-center justify-center">
              <PastelDonut
                slices={[
                  { label: "Valid", pct: cleanDataPct, color: "#e6c4be" },
                  { label: "Missing", pct: missRounded, color: "#94a0b8" },
                  { label: "Outliers", pct: outlRounded, color: "#4e6778" },
                ]}
              />
            </div>
          </div>
        </div>

        {/* BOTTOM MAIN BAND: COLUMN TRACKER & LAUNCH (3) | 30+ ROW WORKSHEET (9) */}
        <div className="grid items-start gap-3.5 lg:grid-cols-12">
          {/* LEFT: COLUMN TRACKER + QUALITY RING + CONFIRM BUTTON */}
          <aside className="flex flex-col border border-[#d6dce5] bg-white lg:col-span-3">
            <div className="font-arial-bold bg-[#94a0b8] px-3 py-1.5 text-center text-[11.5px] uppercase tracking-wider text-white">
              COLUMN TRACKER
            </div>

            {/* Circular Quality Score Gauge (matching Task Tracker) */}
            <div className="flex flex-col items-center border-b border-[#e5e8ee] py-4">
              <div className="relative flex h-24 w-24 items-center justify-center">
                <svg width="96" height="96" viewBox="0 0 96 96" className="-rotate-90">
                  <circle cx="48" cy="48" r="38" fill="none" stroke="#eceef2" strokeWidth="10" />
                  <circle
                    cx="48"
                    cy="48"
                    r="38"
                    fill="none"
                    stroke="#94a0b8"
                    strokeWidth="10"
                    strokeDasharray={`${qDash} ${qCirc}`}
                  />
                </svg>
                <span className="font-arial-rounded absolute text-[17px] text-[#3a4250]">
                  {qualityScore.toFixed(0)}%
                </span>
              </div>
              <p className="mt-1 text-[10.5px] text-[#6d7787]">
                {activeFeatureCount} included · {plan.drop_columns.length} dropped
              </p>
            </div>

            {/* Column Include/Exclude Checklist Table */}
            <div className="max-h-[340px] overflow-y-auto">
              <table className="w-full border-collapse text-[11px]">
                <thead className="sticky top-0 bg-[#e6c4be] text-[#2a313d]">
                  <tr>
                    <th className="font-arial-bold px-2.5 py-1.5 text-left">Column</th>
                    <th className="font-arial-bold px-2 py-1.5 text-left">Type / Flag</th>
                    <th className="font-arial-bold px-2.5 py-1.5 text-center">Keep</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#eef1f5]">
                  {profile.columns.map((c) => {
                    const excluded = plan.drop_columns.includes(c.name);
                    const isTarget = c.name === targetCol;
                    const flagged = c.flags.length > 0;
                    return (
                      <tr
                        key={c.name}
                        className={excluded ? "bg-[#fafbfc] text-[#9aa2af]" : "hover:bg-[#f9fafc]"}
                      >
                        <td
                          className={`max-w-[100px] truncate px-2.5 py-1.5 ${
                            excluded
                              ? "line-through"
                              : isTarget
                              ? "font-arial-bold text-[#4e6778]"
                              : "font-arial-bold text-[#2a313d]"
                          }`}
                          title={c.name}
                        >
                          {c.name}
                        </td>
                        <td className="px-2 py-1.5">
                          <span className={flagged ? "font-arial-bold text-amber-700" : "text-[#6d7787]"}>
                            {isTarget
                              ? "TARGET"
                              : flagged
                              ? c.flags[0].replace(/_/g, " ")
                              : c.inferred_type}
                          </span>
                        </td>
                        <td className="px-2.5 py-1.5 text-center">
                          <input
                            type="checkbox"
                            checked={!excluded}
                            onChange={() => toggleColumn(c.name)}
                            className="h-3.5 w-3.5 accent-[#94a0b8]"
                          />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Warnings, Status & Primary Action Button */}
            <div className="space-y-2 border-t border-[#e5e8ee] bg-[#fafbfc] p-3">
              {primaryWarning && (
                <p className="border border-amber-300 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-900">
                  {primaryWarning}
                </p>
              )}

              {lastActions.length > 0 && (
                <p className="border border-emerald-300 bg-emerald-50 px-2.5 py-1.5 text-[11px] font-bold text-emerald-900">
                  Applied {lastActions.length} cleaning action(s).
                </p>
              )}

              {hasZeroFeatures && (
                <p className="text-[11px] font-bold text-rose-700">
                  Keep at least 1 feature column to train.
                </p>
              )}

              <button
                type="button"
                disabled={loading || hasZeroFeatures}
                onClick={handleConfirmAndTest}
                className="font-arial-bold flex w-full items-center justify-center gap-2 bg-[#4e6778] px-4 py-2.5 text-[12.5px] text-white transition hover:bg-[#3c5261] disabled:opacity-50"
              >
                {loading && <Loader2 className="h-4 w-4 animate-spin" />}
                <span>Confirm Cleanup &amp; Test Algorithms</span>
              </button>
            </div>
          </aside>

          {/* RIGHT: MS EXCEL WORKSHEET (MINIMUM 30 ROWS) */}
          <div className="flex flex-col border border-[#d6dce5] bg-white lg:col-span-9">
            <div className="font-arial-bold flex items-center justify-between bg-[#94a0b8] px-4 py-1.5 text-[11.5px] uppercase tracking-wider text-white">
              <span>DATASET WORKSHEET ({displayRows} ROWS)</span>
              <span className="text-[10.5px] font-normal normal-case text-white/90">
                Uncheck columns in Column Tracker or headers to exclude
              </span>
            </div>

            <div className="max-h-[600px] overflow-auto">
              <table className="w-full border-collapse text-[12px]">
                <thead className="sticky top-0 z-10 bg-[#e6c4be] text-[#2a313d]">
                  <tr className="border-b border-[#d5b3ad]">
                    <th className="font-arial-bold w-11 border-r border-[#d5b3ad] px-2 py-2 text-center">
                      #
                    </th>
                    {cols.map((col) => {
                      const excluded = plan.drop_columns.includes(col);
                      const isTarget = col === targetCol;
                      const meta = colMetaMap.get(col);
                      return (
                        <th
                          key={col}
                          className="whitespace-nowrap border-r border-[#d5b3ad] px-3 py-1.5 text-left align-top"
                        >
                          <label className="flex cursor-pointer items-center gap-1.5">
                            <input
                              type="checkbox"
                              checked={!excluded}
                              onChange={() => toggleColumn(col)}
                              className="h-3.5 w-3.5 accent-[#4e6778]"
                            />
                            <span
                              className={
                                excluded
                                  ? "text-[#7a6d6b] line-through"
                                  : isTarget
                                  ? "font-arial-bold underline"
                                  : "font-arial-bold"
                              }
                            >
                              {col}
                            </span>
                          </label>
                          {meta && (
                            <p className="pl-5 text-[10px] font-normal text-[#4b4342]">
                              {meta.inferred_type}
                              {meta.missing_pct > 0 ? ` · ${meta.missing_pct}% null` : ""}
                            </p>
                          )}
                        </th>
                      );
                    })}
                  </tr>
                </thead>

                <tbody>
                  {Array.from({ length: displayRows }, (_, rowIdx) => {
                    const row = preview[rowIdx];
                    return (
                      <tr
                        key={rowIdx}
                        className={`border-b border-[#eceef2] ${
                          rowIdx % 2 === 0 ? "bg-white" : "bg-[#fbf9f8]"
                        } hover:bg-[#f2f4f8]`}
                      >
                        <td className="border-r border-[#eceef2] bg-[#faf7f5] px-2 py-1.5 text-center text-[11px] text-[#6d7787]">
                          {rowIdx + 1}
                        </td>
                        {cols.map((col) => {
                          const excluded = plan.drop_columns.includes(col);
                          if (!row) {
                            return (
                              <td
                                key={col}
                                className="h-[27px] whitespace-nowrap border-r border-[#eceef2] px-3 py-1"
                              />
                            );
                          }
                          const val = row[col];
                          const numeric = isNumericCell(val);
                          return (
                            <td
                              key={col}
                              className={`whitespace-nowrap border-r border-[#eceef2] px-3 py-1.5 ${
                                numeric ? "text-right" : "text-left"
                              } ${excluded ? "text-[#a4acb8] line-through" : "text-[#2a313d]"}`}
                            >
                              {val === null || val === undefined || val === "" ? (
                                <span className="text-[11px] text-rose-500">null</span>
                              ) : (
                                String(val)
                              )}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
