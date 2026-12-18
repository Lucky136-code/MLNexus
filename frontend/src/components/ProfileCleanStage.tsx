import { useMemo, useState } from "react";
import { ArrowLeft, Check, Loader2 } from "lucide-react";
import bg2 from "../assets/Background2.png";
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

function excelColLetter(index: number): string {
  let n = index;
  let label = "";
  while (n >= 0) {
    label = String.fromCharCode((n % 26) + 65) + label;
    n = Math.floor(n / 26) - 1;
  }
  return label;
}

function isNumericCell(val: unknown): boolean {
  if (typeof val === "number") return !Number.isNaN(val);
  if (typeof val === "string" && val.trim() !== "") {
    return !Number.isNaN(Number(val));
  }
  return false;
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

  const colMetaMap = useMemo(() => {
    const map = new Map<string, ColumnProfile>();
    profile.columns.forEach((c) => map.set(c.name, c));
    return map;
  }, [profile.columns]);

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

  const handleConfirmAndTest = async () => {
    if (hasZeroFeatures) return;
    const activePlan = cleaningMode === "auto" ? profile.suggested_cleaning : plan;
    if (!hasCleanedVersion || cleaningMode === "hitl") {
      await onApplyCleaning(activePlan);
    }
    onProceedToTrain();
  };

  return (
    <div className="font-excel relative min-h-screen w-full overflow-x-hidden bg-[#2b2e34] px-5 py-6 text-[#181b20] sm:px-8">
      {/* Shared Page 1/2 Hardware Grid Backdrop */}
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

      <div className="relative z-10 mx-auto max-w-[1460px] space-y-4">
        {/* TOP HEADER: CHANGE FILE · NAME · ROWS/COLS · QUALITY · CLEANING OPTIONS */}
        <header className="hw3-card flex flex-wrap items-end justify-between gap-6 rounded-[14px] px-6 py-4">
          <div className="flex flex-wrap items-end gap-5">
            <div>
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={onBackToUpload}
                  className="inline-flex items-center gap-1 text-[11px] font-semibold text-[#5a616d] transition hover:text-[#e04819]"
                >
                  <ArrowLeft className="h-3 w-3" />
                  Back to Upload
                </button>
                <span className="text-[#c3c9d4]">·</span>
                <p className="text-[11px] italic tracking-wide text-[#5a616d]">
                  Dataset Preparation Sheet
                </p>
              </div>

              <div className="mt-1 flex items-baseline gap-2.5">
                <h1 className="text-[26px] font-bold leading-none tracking-[-0.02em] text-[#14171c]">
                  {filename}
                </h1>
                {hasCleanedVersion && (
                  <span className="inline-flex items-center gap-1 text-[11px] font-semibold italic text-emerald-700">
                    <Check className="h-3 w-3" strokeWidth={2.6} />
                    cleaned
                  </span>
                )}
              </div>
            </div>

            <div className="hidden h-8 w-px bg-[#c3c9d4] sm:block" />

            <div className="flex items-baseline gap-5 pb-0.5">
              <div>
                <span className="text-[20px] font-bold text-[#14171c]">
                  {nRows.toLocaleString()}
                </span>
                <span className="ml-1.5 text-[12px] italic text-[#525965]">rows</span>
                <span className="mx-2 text-[#9aa2af]">×</span>
                <span className="text-[20px] font-bold text-[#14171c]">{nCols}</span>
                <span className="ml-1.5 text-[12px] italic text-[#525965]">columns</span>
              </div>

              <div className="border-l border-[#c3c9d4] pl-5">
                <span className="text-[11px] uppercase tracking-wider text-[#5a616d]">
                  Quality
                </span>
                <div className="flex items-baseline gap-1.5">
                  <span className="text-[22px] font-bold leading-none text-[#e04819]">
                    {Math.round(qualityScore)}%
                  </span>
                  <span className="text-[11.5px] italic text-[#4d535e]">
                    Grade {qr.grade}
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* Minimal Rectangular Cleaning Mode Selector */}
          <div className="flex items-center gap-3 pb-0.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#555c68]">
              Cleaning
            </span>
            <div className="hw3-well inline-flex rounded-lg p-1">
              <button
                type="button"
                onClick={() => setCleaningMode("auto")}
                className={`rounded-md px-3.5 py-1.5 text-[12px] font-semibold transition ${
                  cleaningMode === "auto"
                    ? "bg-[#ff5a26] text-white"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                Auto Clean
              </button>
              <button
                type="button"
                onClick={() => setCleaningMode("hitl")}
                className={`rounded-md px-3.5 py-1.5 text-[12px] font-semibold transition ${
                  cleaningMode === "hitl"
                    ? "bg-[#ff5a26] text-white"
                    : "text-slate-300 hover:text-white"
                }`}
              >
                Custom (HITL)
              </button>
            </div>
          </div>
        </header>

        {/* SLIM CUSTOM CLEANING BAR WHEN HITL SELECTED */}
        {cleaningMode === "hitl" && (
          <div className="hw3-card flex flex-wrap items-center justify-between gap-4 rounded-[12px] px-5 py-2.5 text-[12.5px] text-[#23272f]">
            <div className="flex flex-wrap items-center gap-6">
              <label className="flex cursor-pointer items-center gap-2 font-medium">
                <input
                  type="checkbox"
                  checked={plan.drop_duplicates}
                  onChange={(e) => setPlan({ ...plan, drop_duplicates: e.target.checked })}
                  className="h-3.5 w-3.5 accent-[#ff5a26]"
                />
                Remove duplicates{" "}
                <span className="italic text-[#5a616d]">({qr.duplicate_rows})</span>
              </label>

              <label className="flex cursor-pointer items-center gap-2 font-medium">
                <input
                  type="checkbox"
                  checked={plan.drop_constant_columns}
                  onChange={(e) =>
                    setPlan({ ...plan, drop_constant_columns: e.target.checked })
                  }
                  className="h-3.5 w-3.5 accent-[#ff5a26]"
                />
                Drop constants{" "}
                <span className="italic text-[#5a616d]">({qr.constant_columns.length})</span>
              </label>

              <label className="flex cursor-pointer items-center gap-2 font-medium">
                <input
                  type="checkbox"
                  checked={plan.coerce_numeric_strings}
                  onChange={(e) =>
                    setPlan({ ...plan, coerce_numeric_strings: e.target.checked })
                  }
                  className="h-3.5 w-3.5 accent-[#ff5a26]"
                />
                Parse formatted numbers
              </label>

              <div className="flex items-center gap-2">
                <span className="text-[12px] italic text-[#525965]">Outliers:</span>
                <select
                  value={plan.outlier_strategy}
                  onChange={(e) =>
                    setPlan({ ...plan, outlier_strategy: e.target.value as OutlierStrategy })
                  }
                  className="rounded-md border border-[#bfc6d1] bg-white px-2.5 py-1 text-[12px] font-medium text-[#181b20] focus:border-[#ff5a26] focus:outline-none"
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
              className="rounded-md bg-[#181b20] px-3.5 py-1.5 text-[12px] font-semibold text-white transition hover:bg-[#ff5a26] disabled:opacity-50"
            >
              Apply Clean
            </button>
          </div>
        )}

        {/* MAIN GRID: MS EXCEL SHEET (LEFT 9) + COMPACT TARGET/HEALTH/RUN BOX (RIGHT 3) */}
        <div className="grid items-start gap-5 lg:grid-cols-12">
          {/* MS EXCEL FORMAT DATASET WORKSHEET */}
          <div className="hw3-card rounded-[14px] p-3 lg:col-span-9">
            <div className="hw3-screen overflow-hidden rounded-[8px]">
              {/* Worksheet Status / Formula Bar */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/15 bg-[#1e2228] px-3.5 py-2 text-[12px]">
                <div className="flex items-center gap-3">
                  <span className="border-b-2 border-[#ff5a26] pb-0.5 text-[12px] font-bold text-white">
                    Sheet1
                  </span>
                  <span className="text-[11.5px] italic text-slate-400">
                    Uncheck headers to drop IDs or unwanted columns
                  </span>
                </div>
                <div className="flex items-center gap-4 text-[11.5px] text-slate-400">
                  <span>
                    <strong className="text-slate-200">{activeFeatureCount}</strong> active features
                  </span>
                  {plan.drop_columns.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setPlan({ ...plan, drop_columns: [] })}
                      className="italic text-[#ff9c7a] underline underline-offset-2 hover:text-white"
                    >
                      Reset ({plan.drop_columns.length} excluded)
                    </button>
                  )}
                </div>
              </div>

              {/* Crisp MS Excel Cell Grid */}
              <div className="max-h-[640px] overflow-auto bg-[#15181c]">
                <table className="w-full border-collapse text-[12.5px]">
                  <thead className="sticky top-0 z-10 select-none">
                    {/* Excel Column Letters (A, B, C...) */}
                    <tr className="border-b border-[#2e333c] bg-[#22262d] text-center text-[11px] text-slate-400">
                      <th className="w-11 border-r border-[#2e333c] bg-[#1a1d23] py-1 font-normal" />
                      {cols.map((col, idx) => (
                        <th
                          key={col}
                          className="border-r border-[#2e333c] px-3 py-1 font-semibold tracking-wide"
                        >
                          {excelColLetter(idx)}
                        </th>
                      ))}
                    </tr>

                    {/* Column Field Headers + Checkboxes + Inline Type / Null Metadata */}
                    <tr className="border-b border-[#3a404b] bg-[#1b1f25]">
                      <th className="w-11 border-r border-[#2e333c] bg-[#1a1d23] px-2 py-2 text-center text-[11px] font-normal italic text-slate-500">
                        Row
                      </th>
                      {cols.map((col) => {
                        const excluded = plan.drop_columns.includes(col);
                        const isTarget = col === targetCol;
                        const meta = colMetaMap.get(col);
                        const flagged = meta && meta.flags.length > 0;
                        return (
                          <th
                            key={col}
                            className="whitespace-nowrap border-r border-[#2e333c] px-3 py-2 text-left align-top"
                          >
                            <label className="flex cursor-pointer items-center gap-2">
                              <input
                                type="checkbox"
                                checked={!excluded}
                                onChange={() => toggleColumn(col)}
                                className="h-3.5 w-3.5 accent-[#ff5a26]"
                              />
                              <span
                                className={
                                  excluded
                                    ? "font-normal italic text-slate-500 line-through"
                                    : isTarget
                                    ? "font-bold text-[#ff7a48]"
                                    : "font-bold text-white"
                                }
                              >
                                {col}
                              </span>
                              {isTarget && !excluded && (
                                <span className="text-[10.5px] font-normal italic text-[#ff9c7a]">
                                  (target)
                                </span>
                              )}
                            </label>
                            {meta && (
                              <p
                                className={`mt-0.5 pl-5 text-[10.5px] font-normal italic ${
                                  flagged ? "text-amber-400" : "text-slate-400"
                                }`}
                              >
                                {meta.inferred_type}
                                {meta.missing_pct > 0 ? ` · ${meta.missing_pct}% null` : ""}
                                {flagged ? ` · ${meta.flags[0].replace(/_/g, " ")}` : ""}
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
                          className={`border-b border-[#252931] ${
                            rowIdx % 2 === 0 ? "bg-[#15181c]" : "bg-[#181c21]"
                          } hover:bg-[#232830]`}
                        >
                          <td className="border-r border-[#2e333c] bg-[#1b1f25] px-2 py-1.5 text-center text-[11px] text-slate-400">
                            {rowIdx + 1}
                          </td>
                          {cols.map((col) => {
                            const excluded = plan.drop_columns.includes(col);
                            if (!row) {
                              return (
                                <td
                                  key={col}
                                  className="h-[29px] whitespace-nowrap border-r border-[#252931] px-3 py-1.5"
                                />
                              );
                            }
                            const val = row[col];
                            const numeric = isNumericCell(val);
                            return (
                              <td
                                key={col}
                                className={`whitespace-nowrap border-r border-[#252931] px-3 py-1.5 ${
                                  numeric ? "text-right" : "text-left"
                                } ${excluded ? "italic text-slate-600" : "text-slate-100"}`}
                              >
                                {val === null || val === undefined || val === "" ? (
                                  <span className="text-[11.5px] italic text-rose-400/80">
                                    null
                                  </span>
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

          {/* RIGHT SMALL BOX: TARGET, HEALTH SUMMARY, WARNINGS & CONFIRM ACTION */}
          <aside className="hw3-card rounded-[14px] p-5 lg:col-span-3">
            <div className="border-b border-[#c5cbd6] pb-3">
              <p className="text-[11px] italic text-[#5a616d]">Pre-training check</p>
              <h2 className="text-[16px] font-bold text-[#14171c]">Model Configuration</h2>
            </div>

            <div className="mt-4 space-y-4">
              <div>
                <label className="block text-[11.5px] font-bold uppercase tracking-wide text-[#424854]">
                  Target Column
                </label>
                <select
                  value={targetCol}
                  onChange={(e) => onChangeTarget(e.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-[#bcc3cf] bg-white px-3 py-2 text-[13px] font-semibold text-[#14171c] focus:border-[#ff5a26] focus:outline-none"
                >
                  <option value="">None (Unsupervised)</option>
                  {profile.columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-[11.5px] font-bold uppercase tracking-wide text-[#424854]">
                  ML Problem Type
                </label>
                <select
                  value={taskType}
                  onChange={(e) => onChangeTaskType(e.target.value as TaskType)}
                  className="mt-1.5 w-full rounded-lg border border-[#bcc3cf] bg-white px-3 py-2 text-[13px] font-semibold text-[#14171c] focus:border-[#ff5a26] focus:outline-none"
                >
                  <option value="auto">
                    Auto ({qr.recommended_task.replace(/_/g, " ")})
                  </option>
                  <option value="binary_classification">Binary Classification</option>
                  <option value="multiclass_classification">Multiclass Classification</option>
                  <option value="regression">Regression</option>
                  <option value="clustering">Clustering</option>
                  <option value="anomaly_detection">Anomaly Detection</option>
                </select>
              </div>

              {/* Essential Compact Health Facts */}
              <div className="space-y-1.5 border-t border-[#c5cbd6] pt-3 text-[12px]">
                <div className="flex justify-between">
                  <span className="italic text-[#525965]">Missing values</span>
                  <span className="font-bold text-[#14171c]">{qr.missing_pct}%</span>
                </div>
                <div className="flex justify-between">
                  <span className="italic text-[#525965]">Outliers detected</span>
                  <span className="font-bold text-[#14171c]">{qr.outlier_pct}%</span>
                </div>
                <div className="flex justify-between">
                  <span className="italic text-[#525965]">Duplicate rows</span>
                  <span className="font-bold text-[#14171c]">{qr.duplicate_rows}</span>
                </div>
                <div className="flex justify-between">
                  <span className="italic text-[#525965]">Active features</span>
                  <span className="font-bold text-[#14171c]">{activeFeatureCount}</span>
                </div>
              </div>

              {primaryWarning && (
                <p className="rounded-md border border-amber-400/60 bg-amber-50 px-3 py-2 text-[11.5px] italic leading-snug text-amber-900">
                  {primaryWarning}
                </p>
              )}

              {lastActions.length > 0 && (
                <p className="rounded-md border border-emerald-400/60 bg-emerald-50 px-3 py-2 text-[11.5px] font-semibold text-emerald-900">
                  Applied {lastActions.length} cleaning action(s) successfully.
                </p>
              )}

              {hasZeroFeatures && (
                <p className="text-[11.5px] font-semibold text-rose-700">
                  Select at least 1 feature column in the sheet to train.
                </p>
              )}

              <button
                type="button"
                disabled={loading || hasZeroFeatures}
                onClick={handleConfirmAndTest}
                className="hw3-orange-cta flex w-full items-center justify-center gap-2 rounded-lg px-4 py-3 text-[13px] font-bold text-white transition active:scale-[0.99] disabled:opacity-50"
              >
                {loading && <Loader2 className="h-4 w-4 animate-spin" />}
                <span>Confirm Cleanup &amp; Test Algorithms</span>
              </button>
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}
