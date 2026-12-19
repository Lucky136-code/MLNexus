import { useState, type ChangeEvent } from "react";
import { ArrowLeft, Download, Loader2, Send, Trophy, Upload } from "lucide-react";
import { api } from "../services/api";
import type {
  BatchPredictionResponse,
  ExperimentResultsResponse,
  SinglePredictionResponse,
} from "../types/automl";
import { PlotlyChart } from "./PlotlyChart";

interface ResultsExplainStageProps {
  mode: "leaderboard" | "xai";
  results: ExperimentResultsResponse;
  sampleRow?: Record<string, unknown>;
  onGoToXai: () => void;
  onBackToLeaderboard: () => void;
  onBackToArena: () => void;
}

export function ResultsExplainStage({
  mode,
  results,
  sampleRow,
  onGoToXai,
  onBackToLeaderboard,
  onBackToArena,
}: ResultsExplainStageProps) {
  const winner = results.winner;
  const featureCols = results.summary?.feature_columns ?? [];

  const [formValues, setFormValues] = useState<Record<string, string>>(() =>
    Object.fromEntries(featureCols.map((c) => [c, ""]))
  );
  const [singlePred, setSinglePred] = useState<SinglePredictionResponse | null>(null);
  const [batchPred, setBatchPred] = useState<BatchPredictionResponse | null>(null);
  const [predError, setPredError] = useState<string | null>(null);
  const [predicting, setPredicting] = useState(false);

  const exportCsv = () => {
    const headers = ["model_name", "family", "primary_score", "train_time_sec", "tuned", "is_winner"];
    const rows = results.leaderboard.map((m) =>
      [m.model_name, m.family, m.primary_score, m.train_time_sec, m.tuned, m.is_winner].join(",")
    );
    const blob = new Blob([[headers.join(","), ...rows].join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `mlnexus_leaderboard_${results.experiment_id.slice(0, 8)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handlePredictSingle = async () => {
    if (!winner) return;
    setPredicting(true);
    setPredError(null);
    try {
      const payload: Record<string, unknown> = {};
      for (const col of featureCols) {
        const raw = formValues[col]?.trim() ?? "";
        if (raw === "") {
          payload[col] = null;
        } else if (!Number.isNaN(Number(raw))) {
          payload[col] = Number(raw);
        } else {
          payload[col] = raw;
        }
      }
      const res = await api.predictSingle(winner.id, payload, true);
      setSinglePred(res);
    } catch (err) {
      setPredError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setPredicting(false);
    }
  };

  const handleBatchUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    if (!winner || !e.target.files?.length) return;
    setPredicting(true);
    setPredError(null);
    try {
      const res = await api.predictBatch(winner.id, e.target.files[0]);
      setBatchPred(res);
    } catch (err) {
      setPredError(err instanceof Error ? err.message : "Batch prediction failed");
    } finally {
      setPredicting(false);
      e.target.value = "";
    }
  };

  const fillSampleRow = () => {
    if (!sampleRow) return;
    const filled: Record<string, string> = {};
    for (const col of featureCols) {
      const v = sampleRow[col];
      filled[col] = v === null || v === undefined ? "" : String(v);
    }
    setFormValues(filled);
  };

  const maxMetricScore = Math.max(
    1e-6,
    ...results.leaderboard.map((m) => Math.abs(m.cv_scores?.mean ?? m.primary_score))
  );
  const runnerUp = results.leaderboard.length > 1 ? results.leaderboard[1] : null;
  const meta = results.selection_reasoning.meta_features ?? {};
  const selectedReasons = (results.selection_reasoning.selected ?? []).filter(
    (s) => !s.reason.startsWith("Exhaustive mode includes all compatible algorithms.")
  );
  const skippedReasons = results.selection_reasoning.skipped ?? [];

  const lightPlotBase = {
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
    font: { color: "#2a313d", family: "Arial, Helvetica, sans-serif", size: 11.5 },
    xaxis: { gridcolor: "#eceef2", zerolinecolor: "#cfd5e0" },
    yaxis: { gridcolor: "#eceef2", zerolinecolor: "#cfd5e0" },
  };

  return (
    <div
      className="min-h-screen w-full overflow-x-hidden bg-[#f6f1ee] px-4 py-5 text-[#2a313d] sm:px-6"
      style={{ fontFamily: "Arial, Helvetica, sans-serif", fontVariantNumeric: "tabular-nums" }}
    >
      <div className="mx-auto max-w-[1480px] space-y-4">
        {mode === "leaderboard" ? (
          <>
            {/* LEADERBOARD TOP WORKBOOK HEADER */}
            {winner && (
              <header className="border border-[#d6dce5] bg-white">
                <div className="font-arial-bold flex flex-wrap items-center justify-between gap-2 bg-[#94a0b8] px-4 py-1.5 text-[11px] uppercase tracking-wider text-white">
                  <div className="flex items-center gap-3">
                    <button
                      type="button"
                      onClick={onBackToArena}
                      className="inline-flex items-center gap-1 text-white/95 hover:text-white"
                    >
                      <ArrowLeft className="h-3.5 w-3.5" />
                      Back to Algorithm Arena
                    </button>
                    <span className="text-white/50">|</span>
                    <span className="inline-flex items-center gap-1.5">
                      <Trophy className="h-3.5 w-3.5" />
                      WINNING CANDIDATE · RANK #1 OF {results.leaderboard.length}
                    </span>
                  </div>
                  <span>{results.task_type.replace(/_/g, " ")}</span>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-6 px-6 py-4">
                  <div>
                    <h1 className="font-arial-rounded text-[28px] leading-tight text-[#4c5b6e]">
                      {winner.model_name}
                    </h1>
                    <p className="mt-1 text-[12px] text-[#5c6675]">
                      <span className="font-arial-bold">{winner.family}</span> ·{" "}
                      {winner.tuned ? "Optuna Hyperparameter Tuned" : "Baseline CV"}
                    </p>
                  </div>

                  <div className="grid grid-cols-3 divide-x divide-[#e5e8ee] border border-[#d6dce5] bg-[#faf8f6] text-center">
                    {winner.cv_scores && (
                      <div className="px-5 py-2.5">
                        <p className="font-arial-bold text-[10px] uppercase tracking-wider text-[#5a6372]">
                          CV {results.optimization_metric}
                        </p>
                        <p className="font-arial-rounded mt-1 text-[22px] leading-none text-[#4e6778]">
                          {winner.cv_scores.mean.toFixed(4)}
                        </p>
                      </div>
                    )}
                    <div className="px-5 py-2.5">
                      <p className="font-arial-bold text-[10px] uppercase tracking-wider text-[#5a6372]">
                        HOLDOUT {results.optimization_metric}
                      </p>
                      <p className="font-arial-rounded mt-1 text-[22px] leading-none text-[#2a313d]">
                        {winner.primary_score.toFixed(4)}
                      </p>
                    </div>
                    <div className="px-5 py-2.5">
                      <p className="font-arial-bold text-[10px] uppercase tracking-wider text-[#5a6372]">
                        TRAIN TIME
                      </p>
                      <p className="font-arial-rounded mt-1 text-[22px] leading-none text-emerald-700">
                        {winner.train_time_sec}s
                      </p>
                    </div>
                  </div>
                </div>
              </header>
            )}

            {/* WORKBOOK ACTION BAR */}
            <div className="flex flex-wrap items-center justify-between gap-3 border border-[#d6dce5] bg-white px-5 py-3">
              <div className="flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  onClick={exportCsv}
                  className="font-arial-bold inline-flex items-center gap-2 border border-[#cfd5e0] bg-[#faf7f5] px-4 py-2 text-[12px] text-[#2a313d] transition hover:border-[#94a0b8]"
                >
                  <Download className="h-3.5 w-3.5 text-[#4e6778]" />
                  Export Leaderboard CSV
                </button>
                {winner && (
                  <a
                    href={api.modelDownloadUrl(winner.id)}
                    className="font-arial-bold inline-flex items-center gap-2 border border-[#cfd5e0] bg-[#faf7f5] px-4 py-2 text-[12px] text-[#2a313d] transition hover:border-[#94a0b8]"
                  >
                    <Download className="h-3.5 w-3.5 text-[#4e6778]" />
                    Download Pipeline (.joblib)
                  </a>
                )}
              </div>

              <button
                type="button"
                onClick={onGoToXai}
                className="font-arial-bold bg-[#4e6778] px-5 py-2.5 text-[12.5px] text-white transition hover:bg-[#3c5261]"
              >
                Explainability &amp; Live Predict
              </button>
            </div>

            {/* MAIN CONTENT: LEADERBOARD TABLE (7 cols) + COMPARISON CHART & SELECTION SUMMARY (5 cols) */}
            <div className="grid items-start gap-4 lg:grid-cols-12">
              {/* LEFT: RANKED LEADERBOARD WORKSHEET */}
              <div className="border border-[#d6dce5] bg-white lg:col-span-7">
                <div className="font-arial-bold flex items-center justify-between bg-[#94a0b8] px-4 py-1.5 text-[11.5px] uppercase tracking-wider text-white">
                  <span>EVALUATED CANDIDATE LEADERBOARD</span>
                  <span className="text-[10.5px] font-normal normal-case text-white/90">
                    Ranked by {results.optimization_metric} CV mean
                  </span>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-[12px]">
                    <thead className="bg-[#e6c4be] text-[#2a313d]">
                      <tr className="border-b border-[#d5b3ad]">
                        <th className="font-arial-bold border-r border-[#d5b3ad] px-3 py-2 text-left">
                          Rank
                        </th>
                        <th className="font-arial-bold border-r border-[#d5b3ad] px-3 py-2 text-left">
                          Algorithm
                        </th>
                        <th className="font-arial-bold border-r border-[#d5b3ad] px-3 py-2 text-left">
                          Family
                        </th>
                        <th className="font-arial-bold border-r border-[#d5b3ad] px-3 py-2 text-right">
                          CV Mean ± Std
                        </th>
                        <th className="font-arial-bold border-r border-[#d5b3ad] px-3 py-2 text-right">
                          Holdout
                        </th>
                        <th className="font-arial-bold border-r border-[#d5b3ad] px-3 py-2 text-right">
                          Overfit Gap
                        </th>
                        <th className="font-arial-bold px-3 py-2 text-right">Time</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#eceef2]">
                      {results.leaderboard.map((m, idx) => {
                        const cvVal = m.cv_scores?.mean ?? m.primary_score;
                        const barPct = Math.max(
                          6,
                          Math.min(100, Math.round((Math.abs(cvVal) / maxMetricScore) * 100))
                        );
                        return (
                          <tr
                            key={m.id}
                            className={
                              m.is_winner
                                ? "bg-emerald-50/75"
                                : idx % 2 === 0
                                ? "bg-white hover:bg-[#f4f6f9]"
                                : "bg-[#fbf9f8] hover:bg-[#f4f6f9]"
                            }
                          >
                            <td className="font-arial-bold border-r border-[#eceef2] px-3 py-2">
                              <span className={m.is_winner ? "text-emerald-800" : "text-[#6d7787]"}>
                                #{idx + 1}
                              </span>
                            </td>
                            <td className="border-r border-[#eceef2] px-3 py-2">
                              <div className="flex items-center gap-2">
                                <span className="font-arial-bold text-[#2a313d]">
                                  {m.model_name}
                                </span>
                                {m.tuned && (
                                  <span className="font-arial-bold bg-[#e6c4be] px-1.5 py-0.5 text-[9.5px] uppercase text-[#2a313d]">
                                    Tuned
                                  </span>
                                )}
                              </div>
                            </td>
                            <td className="border-r border-[#eceef2] px-3 py-2 text-[#5a6372]">
                              {m.family}
                            </td>
                            <td className="border-r border-[#eceef2] px-3 py-2 text-right">
                              <div className="inline-flex flex-col items-end gap-1">
                                <span
                                  className={`font-arial-bold ${
                                    m.is_winner ? "text-emerald-800" : "text-[#2a313d]"
                                  }`}
                                >
                                  {m.cv_scores
                                    ? `${m.cv_scores.mean.toFixed(4)} ± ${m.cv_scores.std.toFixed(4)}`
                                    : m.primary_score.toFixed(4)}
                                </span>
                                <div className="h-1 w-20 bg-[#eceef2]">
                                  <div
                                    className={`h-full ${
                                      m.is_winner ? "bg-emerald-600" : "bg-[#94a0b8]"
                                    }`}
                                    style={{ width: `${barPct}%` }}
                                  />
                                </div>
                              </div>
                            </td>
                            <td className="font-arial-bold border-r border-[#eceef2] px-3 py-2 text-right text-[#2a313d]">
                              {m.primary_score.toFixed(4)}
                            </td>
                            <td className="border-r border-[#eceef2] px-3 py-2 text-right text-[#5a6372]">
                              {m.metrics.overfit_gap !== undefined && m.metrics.overfit_gap !== null
                                ? Number(m.metrics.overfit_gap).toFixed(4)
                                : "—"}
                            </td>
                            <td className="px-3 py-2 text-right text-[#5a6372]">
                              {m.train_time_sec}s
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* RIGHT: CV RANKING CHART + SELECTION SUMMARY */}
              <div className="flex flex-col gap-4 lg:col-span-5">
                <div className="border border-[#d6dce5] bg-white">
                  <div className="font-arial-bold bg-[#94a0b8] px-4 py-1.5 text-center text-[11.5px] uppercase tracking-wider text-white">
                    CV RANKING COMPARISON ({results.optimization_metric})
                  </div>
                  <div className="p-2">
                    <PlotlyChart
                      className="h-80 w-full"
                      data={[
                        {
                          type: "bar",
                          orientation: "h",
                          x: results.leaderboard
                            .map((m) => m.cv_scores?.mean ?? m.primary_score)
                            .reverse(),
                          y: results.leaderboard.map((m) => m.model_name).reverse(),
                          marker: {
                            color: [...results.leaderboard]
                              .reverse()
                              .map((m) => (m.is_winner ? "#4e6778" : "#94a0b8")),
                          },
                        },
                      ]}
                      layout={{
                        ...lightPlotBase,
                        margin: { l: 165, r: 20, t: 18, b: 36 },
                      }}
                    />
                  </div>
                </div>

                <div className="border border-[#d6dce5] bg-white">
                  <div className="font-arial-bold flex items-center justify-between bg-[#94a0b8] px-4 py-1.5 text-[11.5px] uppercase tracking-wider text-white">
                    <span>SELECTION SUMMARY</span>
                    <span className="text-[10.5px] font-normal normal-case">
                      {results.selection_reasoning.mode} · {results.leaderboard.length} evaluated
                    </span>
                  </div>

                  <div className="space-y-3 p-4 text-[12px]">
                    {winner && (
                      <div className="border border-[#e2d4d1] bg-[#faf5f4] px-3.5 py-2.5 text-[#2a313d]">
                        <p>
                          <strong className="font-arial-bold text-[#4e6778]">
                            {winner.model_name}
                          </strong>{" "}
                          won on CV {results.optimization_metric} (
                          <strong className="font-arial-bold">
                            {(winner.cv_scores?.mean ?? winner.primary_score).toFixed(4)}
                          </strong>
                          )
                          {runnerUp
                            ? `, ahead of ${runnerUp.model_name} (${(
                                runnerUp.cv_scores?.mean ?? runnerUp.primary_score
                              ).toFixed(4)})`
                            : ""}
                          .
                        </p>
                        {winner.metrics.overfit_gap !== null &&
                          winner.metrics.overfit_gap !== undefined &&
                          Number(winner.metrics.overfit_gap) > 0.1 && (
                            <p className="mt-1 text-[11px] text-amber-800">
                              Gap note: {Number(winner.metrics.overfit_gap).toFixed(3)} train–test
                              spread; consider stronger regularization if generalizing poorly.
                            </p>
                          )}
                      </div>
                    )}

                    {/* Meta-Profile Summary Row */}
                    <div className="grid grid-cols-2 gap-px border border-[#e5e8ee] bg-[#e5e8ee] text-[11px] sm:grid-cols-4">
                      {meta.n_rows !== undefined && (
                        <div className="bg-white px-2.5 py-1.5">
                          <span className="block text-[9.5px] uppercase text-[#6d7787]">Rows</span>
                          <strong className="font-arial-bold">{String(meta.n_rows)}</strong>
                        </div>
                      )}
                      {meta.n_features !== undefined && (
                        <div className="bg-white px-2.5 py-1.5">
                          <span className="block text-[9.5px] uppercase text-[#6d7787]">
                            Features
                          </span>
                          <strong className="font-arial-bold">{String(meta.n_features)}</strong>
                        </div>
                      )}
                      {meta.size_tier !== undefined && (
                        <div className="bg-white px-2.5 py-1.5">
                          <span className="block text-[9.5px] uppercase text-[#6d7787]">Tier</span>
                          <strong className="font-arial-bold capitalize">
                            {String(meta.size_tier)}
                          </strong>
                        </div>
                      )}
                      {meta.imbalance_ratio !== undefined && meta.imbalance_ratio !== null && (
                        <div className="bg-white px-2.5 py-1.5">
                          <span className="block text-[9.5px] uppercase text-[#6d7787]">
                            Imbalance
                          </span>
                          <strong className="font-arial-bold">{String(meta.imbalance_ratio)}x</strong>
                        </div>
                      )}
                    </div>

                    {(selectedReasons.length > 0 || skippedReasons.length > 0) && (
                      <div className="max-h-40 space-y-1.5 overflow-y-auto border-t border-[#eceef2] pt-2.5 pr-1 text-[11.5px]">
                        {selectedReasons.slice(0, 6).map((s) => (
                          <div key={s.name} className="text-[#3a4250]">
                            <strong className="font-arial-bold text-[#2a313d]">{s.name}:</strong>{" "}
                            {s.reason}
                          </div>
                        ))}
                        {skippedReasons.map((s) => (
                          <div key={s.name} className="text-amber-800">
                            <strong className="font-arial-bold">Skipped {s.name}:</strong>{" "}
                            {s.reason}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </>
        ) : (
          /* STAGE 5: XAI EXPLAINABILITY & LIVE DEPLOYMENT (WORKBOOK THEME) */
          <>
            <header className="border border-[#d6dce5] bg-white">
              <div className="font-arial-bold flex flex-wrap items-center justify-between gap-2 bg-[#94a0b8] px-4 py-1.5 text-[11px] uppercase tracking-wider text-white">
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={onBackToLeaderboard}
                    className="inline-flex items-center gap-1 text-white/95 hover:text-white"
                  >
                    <ArrowLeft className="h-3.5 w-3.5" />
                    Back to Leaderboard
                  </button>
                  <span className="text-white/50">|</span>
                  <button type="button" onClick={onBackToArena} className="hover:underline">
                    Algorithm Arena
                  </button>
                </div>
                <span>{results.explainability?.method ?? "XAI Diagnostics"}</span>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-4 px-6 py-4">
                <div>
                  <h1 className="font-arial-rounded text-[26px] leading-tight text-[#4c5b6e]">
                    Explainability &amp; Live Deployment
                  </h1>
                  <p className="mt-0.5 text-[12px] text-[#5c6675]">
                    Winning Model:{" "}
                    <strong className="font-arial-bold text-[#2a313d]">{winner?.model_name}</strong>
                  </p>
                </div>

                {winner && (
                  <a
                    href={api.modelDownloadUrl(winner.id)}
                    className="font-arial-bold inline-flex items-center gap-2 border border-[#cfd5e0] bg-[#faf7f5] px-4 py-2 text-[12px] text-[#2a313d] transition hover:border-[#94a0b8]"
                  >
                    <Download className="h-3.5 w-3.5 text-[#4e6778]" />
                    Download Pipeline (.joblib)
                  </a>
                )}
              </div>
            </header>

            {/* HUMAN-READABLE DECISION EXPLANATION WORKBOOK PANEL */}
            {(() => {
              const rawTop = results.explainability?.top_features ?? [];
              const totalImp = Math.max(
                1e-9,
                rawTop.reduce((sum, f) => sum + Math.abs(f.importance), 0)
              );
              const topDrivers = rawTop.slice(0, 4).map((f) => ({
                ...f,
                share: Math.round((Math.abs(f.importance) / totalImp) * 100),
              }));
              const top3Share = topDrivers.slice(0, 3).reduce((s, d) => s + d.share, 0);
              const gapVal =
                winner?.metrics.overfit_gap !== undefined && winner?.metrics.overfit_gap !== null
                  ? Number(winner.metrics.overfit_gap)
                  : null;
              const cm = results.diagnostics?.confusion_matrix;
              let holdoutNote = "";
              if (cm && cm.length > 0) {
                const total = cm.flat().reduce((a, b) => a + b, 0);
                const correct = cm.reduce((acc, row, i) => acc + (row[i] ?? 0), 0);
                const acc = total > 0 ? Math.round((correct / total) * 100) : 0;
                holdoutNote = `Holdout classified ${correct} of ${total} test records (${acc}% exact class match).`;
              } else if (winner) {
                holdoutNote = `Achieved ${winner.primary_score.toFixed(4)} holdout ${
                  results.optimization_metric
                } (${(winner.cv_scores?.mean ?? winner.primary_score).toFixed(4)} CV mean).`;
              }

              return (
                <section className="grid gap-4 lg:grid-cols-12">
                  <div className="border border-[#d6dce5] bg-white lg:col-span-7">
                    <div className="font-arial-bold bg-[#94a0b8] px-4 py-1.5 text-[11.5px] uppercase tracking-wider text-white">
                      WHY THE MODEL MAKES THESE DECISIONS
                    </div>
                    <div className="p-4">
                      {topDrivers.length > 0 ? (
                        <>
                          <p className="text-[13px] leading-relaxed text-[#2a313d]">
                            Across <strong className="font-arial-bold">{featureCols.length || rawTop.length}</strong>{" "}
                            features, <strong className="font-arial-bold">{winner?.model_name}</strong>{" "}
                            derives{" "}
                            <strong className="font-arial-bold text-[#4e6778]">{top3Share}%</strong> of
                            its decision weight from{" "}
                            <strong className="font-arial-bold">
                              {topDrivers.slice(0, 3).map((d) => d.feature).join(", ")}
                            </strong>
                            .
                          </p>
                          <div className="mt-3.5 grid gap-2.5 sm:grid-cols-2">
                            {topDrivers.map((d) => (
                              <div
                                key={d.feature}
                                className="border border-[#e2e6ed] bg-[#faf8f6] px-3 py-2"
                              >
                                <div className="flex items-center justify-between text-[12px]">
                                  <span className="font-arial-bold truncate text-[#2a313d]">
                                    {d.feature}
                                  </span>
                                  <span className="font-arial-bold text-[#4e6778]">{d.share}%</span>
                                </div>
                                <div className="mt-1.5 h-1.5 w-full bg-[#e9e4e1]">
                                  <div
                                    className="h-full bg-[#94a0b8]"
                                    style={{ width: `${Math.max(8, d.share)}%` }}
                                  />
                                </div>
                              </div>
                            ))}
                          </div>
                        </>
                      ) : (
                        <p className="text-[12.5px] text-[#4e5766]">
                          {results.explainability?.note ||
                            "This unsupervised pipeline separates groups directly via scaled distance geometry shown in the 2D PCA map below."}
                        </p>
                      )}
                    </div>
                  </div>

                  <div className="flex flex-col border border-[#d6dce5] bg-white lg:col-span-5">
                    <div className="font-arial-bold bg-[#94a0b8] px-4 py-1.5 text-[11.5px] uppercase tracking-wider text-white">
                      DECISION RELIABILITY CHECK
                    </div>
                    <div className="flex flex-1 flex-col justify-between p-4">
                      <p className="text-[13px] leading-relaxed text-[#2a313d]">{holdoutNote}</p>

                      {gapVal !== null && (
                        <p
                          className={`mt-3 border px-3 py-2 text-[11.5px] ${
                            gapVal <= 0.08
                              ? "border-emerald-300 bg-emerald-50 text-emerald-900"
                              : "border-amber-300 bg-amber-50 text-amber-900"
                          }`}
                        >
                          {gapVal <= 0.08
                            ? `Tight generalization (${gapVal.toFixed(3)} train–test gap): decisions remain consistent on unseen data.`
                            : `Moderate overfit gap (${gapVal.toFixed(3)}): model memorizes minor training patterns slightly.`}
                        </p>
                      )}
                    </div>
                  </div>
                </section>
              );
            })()}

            {/* DIAGNOSTIC PLOTS IN CLEAN WORKBOOK FRAMES */}
            {(() => {
              const topFeatures = [...(results.explainability?.top_features ?? [])].reverse();
              const diag = results.diagnostics ?? {};
              return (
                <div className="grid gap-4 lg:grid-cols-2">
                  {topFeatures.length > 0 && (
                    <div className="border border-[#d6dce5] bg-white">
                      <div className="font-arial-bold bg-[#94a0b8] px-4 py-1.5 text-center text-[11.5px] uppercase tracking-wider text-white">
                        GLOBAL FEATURE IMPORTANCE
                      </div>
                      <div className="p-2">
                        <PlotlyChart
                          className="h-80 w-full"
                          data={[
                            {
                              type: "bar",
                              orientation: "h",
                              x: topFeatures.map((f) => f.importance),
                              y: topFeatures.map((f) => f.feature),
                              marker: { color: "#4e6778" },
                            },
                          ]}
                          layout={{
                            ...lightPlotBase,
                            margin: { l: 150, r: 24, t: 18, b: 36 },
                          }}
                        />
                      </div>
                    </div>
                  )}

                  {diag.confusion_matrix && (
                    <div className="border border-[#d6dce5] bg-white">
                      <div className="font-arial-bold bg-[#94a0b8] px-4 py-1.5 text-center text-[11.5px] uppercase tracking-wider text-white">
                        HOLDOUT CONFUSION MATRIX
                      </div>
                      <div className="p-2">
                        <PlotlyChart
                          className="h-80 w-full"
                          data={[
                            {
                              type: "heatmap",
                              z: diag.confusion_matrix,
                              x: results.summary?.class_names,
                              y: results.summary?.class_names,
                              colorscale: "Blues",
                            },
                          ]}
                          layout={{
                            ...lightPlotBase,
                            margin: { l: 70, r: 24, t: 24, b: 50 },
                            xaxis: { ...lightPlotBase.xaxis, title: { text: "Predicted" } },
                            yaxis: {
                              ...lightPlotBase.yaxis,
                              title: { text: "Actual" },
                              autorange: "reversed",
                            },
                          }}
                        />
                      </div>
                    </div>
                  )}

                  {diag.actual_sample && diag.predicted_sample && (
                    <div className="border border-[#d6dce5] bg-white">
                      <div className="font-arial-bold bg-[#94a0b8] px-4 py-1.5 text-center text-[11.5px] uppercase tracking-wider text-white">
                        ACTUAL VS PREDICTED (SAMPLE)
                      </div>
                      <div className="p-2">
                        <PlotlyChart
                          className="h-80 w-full"
                          data={[
                            {
                              type: "scatter",
                              mode: "markers",
                              x: diag.actual_sample,
                              y: diag.predicted_sample,
                              marker: { color: "#4e6778", size: 8, opacity: 0.8 },
                            },
                          ]}
                          layout={{
                            ...lightPlotBase,
                            margin: { l: 60, r: 24, t: 24, b: 48 },
                            xaxis: { ...lightPlotBase.xaxis, title: { text: "Actual" } },
                            yaxis: { ...lightPlotBase.yaxis, title: { text: "Predicted" } },
                          }}
                        />
                      </div>
                    </div>
                  )}

                  {diag.pca_2d && diag.labels_sample && (
                    <div className="border border-[#d6dce5] bg-white">
                      <div className="font-arial-bold bg-[#94a0b8] px-4 py-1.5 text-center text-[11.5px] uppercase tracking-wider text-white">
                        2D PCA CLUSTER / ANOMALY MAP
                      </div>
                      <div className="p-2">
                        <PlotlyChart
                          className="h-80 w-full"
                          data={[
                            {
                              type: "scatter",
                              mode: "markers",
                              x: diag.pca_2d.map((p) => p[0]),
                              y: diag.pca_2d.map((p) => p[1]),
                              marker: {
                                color: diag.labels_sample,
                                colorscale: "Portland",
                                size: 7,
                              },
                            },
                          ]}
                          layout={{
                            ...lightPlotBase,
                            margin: { l: 60, r: 24, t: 24, b: 48 },
                            xaxis: { ...lightPlotBase.xaxis, title: { text: "PC1" } },
                            yaxis: { ...lightPlotBase.yaxis, title: { text: "PC2" } },
                          }}
                        />
                      </div>
                    </div>
                  )}
                </div>
              );
            })()}

            {/* LIVE PREDICTION API PLAYGROUND */}
            {winner && featureCols.length > 0 && (
              <section className="border border-[#d6dce5] bg-white">
                <div className="font-arial-bold flex flex-wrap items-center justify-between gap-2 bg-[#94a0b8] px-4 py-1.5 text-[11.5px] uppercase tracking-wider text-white">
                  <span>LIVE PREDICTION PLAYGROUND</span>
                  <span className="text-[10.5px] font-normal normal-case text-white/90">
                    Single-row explanation &amp; CSV batch inference
                  </span>
                </div>

                <div className="p-5">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#eceef2] pb-3.5">
                    <div className="flex flex-wrap items-center gap-2.5">
                      <button
                        type="button"
                        disabled={predicting}
                        onClick={handlePredictSingle}
                        className="font-arial-bold inline-flex items-center gap-2 bg-[#4e6778] px-5 py-2 text-[12.5px] text-white transition hover:bg-[#3c5261] disabled:opacity-60"
                      >
                        {predicting ? (
                          <Loader2 className="h-4 w-4 animate-spin" />
                        ) : (
                          <Send className="h-4 w-4" />
                        )}
                        <span>Explain &amp; Predict Row</span>
                      </button>

                      {sampleRow && (
                        <button
                          type="button"
                          onClick={fillSampleRow}
                          className="font-arial-bold border border-[#cfd5e0] bg-[#faf7f5] px-4 py-2 text-[12px] text-[#2a313d] transition hover:border-[#94a0b8]"
                        >
                          Fill Sample Row
                        </button>
                      )}
                    </div>

                    <label className="font-arial-bold inline-flex cursor-pointer items-center gap-2 border border-[#cfd5e0] bg-[#faf7f5] px-4 py-2 text-[12px] text-[#2a313d] transition hover:border-[#94a0b8]">
                      <Upload className="h-3.5 w-3.5 text-[#4e6778]" />
                      <span>Batch Predict CSV</span>
                      <input
                        type="file"
                        accept=".csv,.tsv,.xlsx"
                        className="hidden"
                        onChange={handleBatchUpload}
                      />
                    </label>
                  </div>

                  <div className="mt-4 grid gap-3 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
                    {featureCols.map((col) => (
                      <div key={col}>
                        <label className="font-arial-bold block truncate text-[11px] uppercase tracking-wide text-[#4e5766]">
                          {col}
                        </label>
                        <input
                          type="text"
                          placeholder="Value (optional)"
                          value={formValues[col] ?? ""}
                          onChange={(e) => setFormValues({ ...formValues, [col]: e.target.value })}
                          className="mt-1 w-full border border-[#cfd5e0] bg-[#fafbfc] px-3 py-1.5 text-[12.5px] font-bold text-[#2a313d] focus:border-[#4e6778] focus:bg-white focus:outline-none"
                        />
                      </div>
                    ))}
                  </div>

                  {predError && (
                    <p className="mt-3 border border-rose-300 bg-rose-50 px-3 py-2 text-xs font-bold text-rose-800">
                      {predError}
                    </p>
                  )}

                  {singlePred &&
                    (() => {
                      const contribs = singlePred.local_explanation ?? [];
                      const pos = contribs.filter((c) => c.contribution > 0).slice(0, 2);
                      const neg = contribs.filter((c) => c.contribution < 0).slice(0, 2);
                      const maxAbs = Math.max(
                        1e-6,
                        ...contribs.map((c) => Math.abs(c.contribution))
                      );

                      return (
                        <div className="mt-5 border border-[#d6dce5] bg-[#faf8f6]">
                          <div className="font-arial-bold bg-[#e6c4be] px-4 py-1.5 text-[11px] uppercase tracking-wider text-[#2a313d]">
                            DECISION EXPLANATION
                          </div>
                          <div className="space-y-4 p-5">
                            <p className="border-b border-[#e5e8ee] pb-3 text-[13.5px] leading-relaxed text-[#2a313d]">
                              Model decided{" "}
                              <strong className="font-arial-bold text-[#4e6778]">
                                {String(singlePred.prediction)}
                              </strong>
                              {pos.length > 0
                                ? `, pushed upward primarily by ${pos
                                    .map((p) => `${p.feature} (+${p.contribution})`)
                                    .join(" and ")}`
                                : ""}
                              {neg.length > 0
                                ? `, offset by ${neg
                                    .map((n) => `${n.feature} (${n.contribution})`)
                                    .join(" and ")}`
                                : ""}
                              .
                            </p>

                            <div className="grid gap-5 md:grid-cols-2">
                              <div>
                                <p className="font-arial-bold text-[10.5px] uppercase tracking-wider text-[#5a6372]">
                                  Predicted Output
                                </p>
                                <p className="font-arial-rounded mt-1 text-[30px] text-[#4c5b6e]">
                                  {String(singlePred.prediction)}
                                </p>
                                {singlePred.probabilities && (
                                  <div className="mt-3 space-y-1 text-[12px]">
                                    {Object.entries(singlePred.probabilities).map(([cls, prob]) => (
                                      <div key={cls} className="flex justify-between">
                                        <span className="text-[#4e5766]">{cls}</span>
                                        <span className="font-arial-bold text-[#2a313d]">
                                          {(prob * 100).toFixed(1)}%
                                        </span>
                                      </div>
                                    ))}
                                  </div>
                                )}
                              </div>

                              {contribs.length > 0 && (
                                <div>
                                  <p className="font-arial-bold text-[10.5px] uppercase tracking-wider text-[#5a6372]">
                                    Feature Contributions (Push Up vs Pull Down)
                                  </p>
                                  <ul className="mt-2 space-y-2 text-[12px]">
                                    {contribs.slice(0, 6).map((item) => {
                                      const positive = item.contribution >= 0;
                                      const barW = Math.max(
                                        8,
                                        Math.round((Math.abs(item.contribution) / maxAbs) * 100)
                                      );
                                      return (
                                        <li key={item.feature} className="space-y-1">
                                          <div className="flex justify-between">
                                            <span className="truncate pr-2 text-[#2a313d]">
                                              {item.feature}
                                            </span>
                                            <span
                                              className={
                                                positive
                                                  ? "font-arial-bold text-emerald-700"
                                                  : "font-arial-bold text-rose-700"
                                              }
                                            >
                                              {positive
                                                ? `+${item.contribution}`
                                                : item.contribution}
                                            </span>
                                          </div>
                                          <div className="h-1.5 w-full bg-[#e9e4e1]">
                                            <div
                                              className={`h-full ${
                                                positive ? "bg-emerald-600" : "bg-rose-500"
                                              }`}
                                              style={{ width: `${barW}%` }}
                                            />
                                          </div>
                                        </li>
                                      );
                                    })}
                                  </ul>
                                </div>
                              )}
                            </div>
                          </div>
                        </div>
                      );
                    })()}

                  {batchPred && (
                    <div className="mt-4 border border-emerald-300 bg-emerald-50 p-4 text-[12.5px] text-emerald-950">
                      <p className="font-arial-bold">
                        Batch Prediction Complete: {batchPred.n_rows} rows scored
                      </p>
                      <p className="mt-1">
                        First 10 predictions: {batchPred.predictions.slice(0, 10).join(", ")}
                      </p>
                    </div>
                  )}
                </div>
              </section>
            )}
          </>
        )}
      </div>
    </div>
  );
}
