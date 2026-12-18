import { useState, type ChangeEvent } from "react";
import { ArrowLeft, Download, Loader2, Send, Trophy, Upload } from "lucide-react";
import bg2 from "../assets/Background2.png";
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

  const darkPlotBase = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#cbd5e1", family: "Calibri, Segoe UI, Arial, sans-serif", size: 12 },
    xaxis: { gridcolor: "rgba(255,255,255,0.08)", zerolinecolor: "rgba(255,255,255,0.12)" },
    yaxis: { gridcolor: "rgba(255,255,255,0.08)", zerolinecolor: "rgba(255,255,255,0.12)" },
  };

  return (
    <div className="font-excel relative min-h-screen w-full overflow-x-hidden bg-[#2b2e34] px-5 py-6 text-[#181b20] sm:px-8">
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

      <div className="relative z-10 mx-auto max-w-[1460px] space-y-5">
        {mode === "leaderboard" ? (
          <>
            {/* LEADERBOARD TOP HARDWARE CONSOLE */}
            {winner && (
              <header className="hw3-card rounded-[16px] p-3.5">
                <div className="hw3-screen flex flex-wrap items-center justify-between gap-6 rounded-[10px] px-6 py-5 text-white">
                  <div>
                    <div className="flex flex-wrap items-center gap-3">
                      <button
                        type="button"
                        onClick={onBackToArena}
                        className="inline-flex items-center gap-1 text-[11.5px] font-semibold text-slate-400 transition hover:text-[#ff7a48]"
                      >
                        <ArrowLeft className="h-3.5 w-3.5" />
                        Back to Algorithm Arena
                      </button>
                      <span className="text-slate-600">·</span>
                      <span className="inline-flex items-center gap-1.5 text-[11.5px] font-semibold italic text-[#ff8862]">
                        <Trophy className="h-3.5 w-3.5" />
                        Winning Candidate · Rank #1 of {results.leaderboard.length}
                      </span>
                    </div>

                    <h1 className="mt-1.5 text-[28px] font-bold leading-tight tracking-[-0.02em] text-white">
                      {winner.model_name}
                    </h1>
                    <p className="mt-1 text-[12.5px] italic text-slate-400">
                      {winner.family} · {winner.tuned ? "Optuna Hyperparameter Tuned" : "Baseline CV"} ·{" "}
                      {results.task_type.replace(/_/g, " ")}
                    </p>
                  </div>

                  <div className="flex flex-wrap gap-3">
                    {winner.cv_scores && (
                      <div className="rounded-xl border border-[#ff5a26]/40 bg-white/[0.04] px-5 py-3 text-right">
                        <p className="text-[11px] uppercase tracking-wider text-slate-400">
                          CV {results.optimization_metric}
                        </p>
                        <p className="mt-0.5 text-[24px] font-bold leading-none text-[#ff5a26]">
                          {winner.cv_scores.mean.toFixed(4)}
                        </p>
                      </div>
                    )}
                    <div className="rounded-xl border border-white/15 bg-white/[0.04] px-5 py-3 text-right">
                      <p className="text-[11px] uppercase tracking-wider text-slate-400">
                        Holdout {results.optimization_metric}
                      </p>
                      <p className="mt-0.5 text-[24px] font-bold leading-none text-white">
                        {winner.primary_score.toFixed(4)}
                      </p>
                    </div>
                    <div className="rounded-xl border border-white/15 bg-white/[0.04] px-5 py-3 text-right">
                      <p className="text-[11px] uppercase tracking-wider text-slate-400">
                        Train Time
                      </p>
                      <p className="mt-0.5 text-[24px] font-bold leading-none text-emerald-400">
                        {winner.train_time_sec}s
                      </p>
                    </div>
                  </div>
                </div>
              </header>
            )}

            {/* ACTION BAR */}
            <div className="hw3-card flex flex-wrap items-center justify-between gap-3 rounded-[14px] px-5 py-3">
              <div className="flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  onClick={exportCsv}
                  className="inline-flex items-center gap-2 rounded-lg border border-[#c3c9d4] bg-white px-4 py-2 text-[12.5px] font-semibold text-[#181b20] transition hover:border-[#ff5a26]"
                >
                  <Download className="h-3.5 w-3.5 text-[#ff5a26]" />
                  Export Leaderboard CSV
                </button>
                {winner && (
                  <a
                    href={api.modelDownloadUrl(winner.id)}
                    className="inline-flex items-center gap-2 rounded-lg border border-[#c3c9d4] bg-white px-4 py-2 text-[12.5px] font-semibold text-[#181b20] transition hover:border-[#ff5a26]"
                  >
                    <Download className="h-3.5 w-3.5 text-[#ff5a26]" />
                    Download Pipeline (.joblib)
                  </a>
                )}
              </div>

              <button
                type="button"
                onClick={onGoToXai}
                className="hw3-orange-cta rounded-lg px-5 py-2.5 text-[13px] font-bold text-white transition active:scale-[0.99]"
              >
                Explainability &amp; Live Predict
              </button>
            </div>

            {/* MAIN CONTENT: OLED LEADERBOARD TABLE (7 cols) + COMPARISON CHART & REASONING (5 cols) */}
            <div className="grid items-start gap-5 lg:grid-cols-12">
              {/* LEFT: LEADERBOARD TABLE INSIDE HARDWARE OLED DISPLAY */}
              <div className="hw3-card rounded-[16px] p-3 lg:col-span-7">
                <div className="hw3-screen overflow-hidden rounded-[10px]">
                  <div className="flex items-center justify-between border-b border-white/15 bg-[#1e2228] px-4 py-2.5">
                    <h2 className="text-[14px] font-bold text-white">
                      Evaluated Candidate Leaderboard
                    </h2>
                    <span className="text-[11.5px] italic text-slate-400">
                      Sorted by {results.optimization_metric} cross-validation mean
                    </span>
                  </div>

                  <div className="overflow-x-auto bg-[#15181c]">
                    <table className="w-full border-collapse text-[12.5px]">
                      <thead className="border-b border-[#2e333c] bg-[#1b1f25] text-slate-300">
                        <tr>
                          <th className="px-4 py-2.5 text-left font-bold">Rank</th>
                          <th className="px-4 py-2.5 text-left font-bold">Algorithm</th>
                          <th className="px-4 py-2.5 text-left font-bold">Family</th>
                          <th className="px-4 py-2.5 text-right font-bold">CV Mean ± Std</th>
                          <th className="px-4 py-2.5 text-right font-bold">Holdout</th>
                          <th className="px-4 py-2.5 text-right font-bold">Overfit Gap</th>
                          <th className="px-4 py-2.5 text-right font-bold">Time</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#252931]">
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
                                  ? "bg-[#ff5a26]/12"
                                  : "hover:bg-white/[0.04]"
                              }
                            >
                              <td className="px-4 py-2.5 font-bold">
                                <span
                                  className={
                                    m.is_winner ? "text-[#ff7a48]" : "text-slate-400"
                                  }
                                >
                                  #{idx + 1}
                                </span>
                              </td>
                              <td className="px-4 py-2.5">
                                <div className="flex items-center gap-2">
                                  <span
                                    className={
                                      m.is_winner
                                        ? "font-bold text-white"
                                        : "font-semibold text-slate-200"
                                    }
                                  >
                                    {m.model_name}
                                  </span>
                                  {m.tuned && (
                                    <span className="rounded bg-[#ff5a26]/20 px-1.5 py-0.5 text-[10px] font-bold uppercase text-[#ff8862]">
                                      Tuned
                                    </span>
                                  )}
                                </div>
                              </td>
                              <td className="px-4 py-2.5 text-slate-400">{m.family}</td>
                              <td className="px-4 py-2.5 text-right">
                                <div className="inline-flex flex-col items-end gap-1">
                                  <span
                                    className={`font-bold ${
                                      m.is_winner ? "text-[#ff7a48]" : "text-white"
                                    }`}
                                  >
                                    {m.cv_scores
                                      ? `${m.cv_scores.mean.toFixed(4)} ± ${m.cv_scores.std.toFixed(4)}`
                                      : m.primary_score.toFixed(4)}
                                  </span>
                                  <div className="h-1 w-20 overflow-hidden rounded-full bg-white/10">
                                    <div
                                      className={`h-full ${
                                        m.is_winner ? "bg-[#ff5a26]" : "bg-slate-400"
                                      }`}
                                      style={{ width: `${barPct}%` }}
                                    />
                                  </div>
                                </div>
                              </td>
                              <td className="px-4 py-2.5 text-right text-slate-200">
                                {m.primary_score.toFixed(4)}
                              </td>
                              <td className="px-4 py-2.5 text-right text-slate-400">
                                {m.metrics.overfit_gap !== undefined && m.metrics.overfit_gap !== null
                                  ? Number(m.metrics.overfit_gap).toFixed(4)
                                  : "—"}
                              </td>
                              <td className="px-4 py-2.5 text-right text-slate-300">
                                {m.train_time_sec}s
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>

              {/* RIGHT: BENCHMARK BAR CHART + ACCURATE CONCISE SELECTION REASONING */}
              <div className="flex flex-col gap-5 lg:col-span-5">
                <div className="hw3-card rounded-[16px] p-3">
                  <div className="hw3-screen rounded-[10px] p-3">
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
                              .map((m) => (m.is_winner ? "#ff5a26" : "#64748b")),
                          },
                        },
                      ]}
                      layout={{
                        ...darkPlotBase,
                        title: {
                          text: `CV Ranking (${results.optimization_metric})`,
                          font: { color: "#f8fafc", size: 14 },
                        },
                        margin: { l: 165, r: 20, t: 40, b: 36 },
                      }}
                    />
                  </div>
                </div>

                <div className="hw3-card rounded-[16px] p-4">
                  <div className="flex items-center justify-between border-b border-[#c3c9d4] pb-2.5">
                    <h3 className="text-[14px] font-bold text-[#14171c]">
                      Selection Summary
                    </h3>
                    <span className="text-[11.5px] italic text-[#525965]">
                      {results.selection_reasoning.mode} · {results.leaderboard.length} evaluated
                    </span>
                  </div>

                  {/* Concise Winner Rationale */}
                  {winner && (
                    <div className="mt-3 rounded-lg border border-[#c8ced8] bg-white/85 px-3.5 py-2.5 text-[12px] text-[#181b20]">
                      <p>
                        <strong className="text-[#e04819]">{winner.model_name}</strong> won on CV{" "}
                        {results.optimization_metric} (
                        <strong>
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
                          <p className="mt-1 text-[11px] italic text-amber-800">
                            Gap note: {Number(winner.metrics.overfit_gap).toFixed(3)} train–test spread;
                            try stronger regularization or fewer features if generalizing poorly.
                          </p>
                        )}
                    </div>
                  )}

                  {/* Compact Meta-Feature Facts */}
                  <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[11.5px] text-[#424854]">
                    {meta.n_rows !== undefined && (
                      <span>
                        Train rows: <strong>{String(meta.n_rows)}</strong>
                      </span>
                    )}
                    {meta.n_features !== undefined && (
                      <span>
                        Features: <strong>{String(meta.n_features)}</strong>
                      </span>
                    )}
                    {meta.size_tier !== undefined && (
                      <span>
                        Tier: <strong className="capitalize">{String(meta.size_tier)}</strong>
                      </span>
                    )}
                    {meta.imbalance_ratio !== undefined && meta.imbalance_ratio !== null && (
                      <span>
                        Imbalance: <strong>{String(meta.imbalance_ratio)}x</strong>
                      </span>
                    )}
                  </div>

                  {/* Distinct Per-Algorithm or Skipped Notes (no duplicate boilerplate) */}
                  {(selectedReasons.length > 0 || skippedReasons.length > 0) && (
                    <div className="mt-3 max-h-40 space-y-1.5 overflow-y-auto border-t border-[#c3c9d4] pt-2.5 pr-1 text-[11.5px]">
                      {selectedReasons.slice(0, 6).map((s) => (
                        <div key={s.name} className="text-[#272c35]">
                          <strong className="text-[#14171c]">{s.name}:</strong>{" "}
                          <span className="italic text-[#4f5662]">{s.reason}</span>
                        </div>
                      ))}
                      {skippedReasons.map((s) => (
                        <div key={s.name} className="text-amber-900">
                          <strong>Skipped {s.name}:</strong>{" "}
                          <span className="italic">{s.reason}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          </>
        ) : (
          /* STAGE 5: XAI EXPLAINABILITY & LIVE PREDICT PLAYGROUND */
          <>
            <header className="hw3-card flex flex-wrap items-end justify-between gap-4 rounded-[14px] px-6 py-4">
              <div>
                <div className="flex flex-wrap items-center gap-3">
                  <button
                    type="button"
                    onClick={onBackToLeaderboard}
                    className="inline-flex items-center gap-1 text-[11.5px] font-semibold text-[#5a616d] transition hover:text-[#e04819]"
                  >
                    <ArrowLeft className="h-3.5 w-3.5" />
                    Back to Leaderboard
                  </button>
                  <span className="text-[#c3c9d4]">·</span>
                  <button
                    type="button"
                    onClick={onBackToArena}
                    className="text-[11.5px] font-semibold text-[#5a616d] transition hover:text-[#e04819]"
                  >
                    Algorithm Arena
                  </button>
                </div>
                <h1 className="mt-1 text-[25px] font-bold leading-none tracking-[-0.02em] text-[#14171c]">
                  Explainability &amp; Live Deployment
                </h1>
                <p className="mt-1 text-[12.5px] italic text-[#525965]">
                  {winner?.model_name} · {results.explainability?.method ?? "Diagnostic Summary"}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                {winner && (
                  <a
                    href={api.modelDownloadUrl(winner.id)}
                    className="inline-flex items-center gap-2 rounded-lg border border-[#c3c9d4] bg-white px-4 py-2 text-[12.5px] font-semibold text-[#181b20] transition hover:border-[#ff5a26]"
                  >
                    <Download className="h-3.5 w-3.5 text-[#ff5a26]" />
                    Download Pipeline (.joblib)
                  </a>
                )}
              </div>
            </header>

            {/* HUMAN-READABLE DECISION EXPLANATION PANEL */}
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
                <section className="hw3-card rounded-[16px] p-3.5">
                  <div className="hw3-screen grid gap-5 rounded-[10px] p-5 text-white lg:grid-cols-12">
                    <div className="lg:col-span-7">
                      <p className="text-[11px] font-bold uppercase tracking-wider text-[#ff8862]">
                        Why the Model Makes These Decisions
                      </p>
                      {topDrivers.length > 0 ? (
                        <>
                          <p className="mt-1.5 text-[14px] leading-relaxed text-slate-200">
                            Across <strong>{featureCols.length || rawTop.length}</strong> features,{" "}
                            <strong>{winner?.model_name}</strong> derives{" "}
                            <strong className="text-[#ff8862]">{top3Share}%</strong> of its decision
                            weight from{" "}
                            <strong>{topDrivers.slice(0, 3).map((d) => d.feature).join(", ")}</strong>.
                          </p>
                          <div className="mt-3.5 grid gap-2.5 sm:grid-cols-2">
                            {topDrivers.map((d) => (
                              <div
                                key={d.feature}
                                className="rounded-lg border border-white/10 bg-white/[0.04] px-3 py-2"
                              >
                                <div className="flex items-center justify-between text-[12px]">
                                  <span className="truncate font-bold text-white">{d.feature}</span>
                                  <span className="font-bold text-[#ff8862]">{d.share}%</span>
                                </div>
                                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                                  <div
                                    className="h-full rounded-full bg-[#ff5a26]"
                                    style={{ width: `${Math.max(8, d.share)}%` }}
                                  />
                                </div>
                              </div>
                            ))}
                          </div>
                        </>
                      ) : (
                        <p className="mt-1.5 text-[13px] italic text-slate-300">
                          {results.explainability?.note ||
                            "This unsupervised pipeline separates groups directly via scaled distance geometry shown in the 2D PCA map below."}
                        </p>
                      )}
                    </div>

                    <div className="flex flex-col justify-between rounded-xl border border-white/10 bg-white/[0.03] p-4 lg:col-span-5">
                      <div>
                        <p className="text-[11px] font-bold uppercase tracking-wider text-emerald-400">
                          Decision Reliability Check
                        </p>
                        <p className="mt-1.5 text-[13px] leading-relaxed text-slate-200">
                          {holdoutNote}
                        </p>
                      </div>

                      {gapVal !== null && (
                        <p
                          className={`mt-3 rounded-lg border px-3 py-2 text-[11.5px] italic ${
                            gapVal <= 0.08
                              ? "border-emerald-400/30 bg-emerald-500/10 text-emerald-200"
                              : "border-amber-400/35 bg-amber-500/10 text-amber-200"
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

            {/* DIAGNOSTIC PLOTS INSIDE DARK OLED FRAMES */}
            {(() => {
              const topFeatures = [...(results.explainability?.top_features ?? [])].reverse();
              const diag = results.diagnostics ?? {};
              return (
                <div className="grid gap-5 lg:grid-cols-2">
                  {topFeatures.length > 0 && (
                    <div className="hw3-card rounded-[16px] p-3">
                      <div className="hw3-screen rounded-[10px] p-3">
                        <PlotlyChart
                          className="h-80 w-full"
                          data={[
                            {
                              type: "bar",
                              orientation: "h",
                              x: topFeatures.map((f) => f.importance),
                              y: topFeatures.map((f) => f.feature),
                              marker: { color: "#ff5a26" },
                            },
                          ]}
                          layout={{
                            ...darkPlotBase,
                            title: {
                              text: "Global Feature Importance",
                              font: { color: "#f8fafc", size: 14 },
                            },
                            margin: { l: 150, r: 24, t: 44, b: 40 },
                          }}
                        />
                      </div>
                    </div>
                  )}

                  {diag.confusion_matrix && (
                    <div className="hw3-card rounded-[16px] p-3">
                      <div className="hw3-screen rounded-[10px] p-3">
                        <PlotlyChart
                          className="h-80 w-full"
                          data={[
                            {
                              type: "heatmap",
                              z: diag.confusion_matrix,
                              x: results.summary?.class_names,
                              y: results.summary?.class_names,
                              colorscale: "Oranges",
                            },
                          ]}
                          layout={{
                            ...darkPlotBase,
                            title: {
                              text: "Holdout Confusion Matrix",
                              font: { color: "#f8fafc", size: 14 },
                            },
                            xaxis: { ...darkPlotBase.xaxis, title: { text: "Predicted" } },
                            yaxis: {
                              ...darkPlotBase.yaxis,
                              title: { text: "Actual" },
                              autorange: "reversed",
                            },
                          }}
                        />
                      </div>
                    </div>
                  )}

                  {diag.actual_sample && diag.predicted_sample && (
                    <div className="hw3-card rounded-[16px] p-3">
                      <div className="hw3-screen rounded-[10px] p-3">
                        <PlotlyChart
                          className="h-80 w-full"
                          data={[
                            {
                              type: "scatter",
                              mode: "markers",
                              x: diag.actual_sample,
                              y: diag.predicted_sample,
                              marker: { color: "#ff5a26", size: 8, opacity: 0.85 },
                            },
                          ]}
                          layout={{
                            ...darkPlotBase,
                            title: {
                              text: "Actual vs Predicted (Sample)",
                              font: { color: "#f8fafc", size: 14 },
                            },
                            xaxis: { ...darkPlotBase.xaxis, title: { text: "Actual" } },
                            yaxis: { ...darkPlotBase.yaxis, title: { text: "Predicted" } },
                          }}
                        />
                      </div>
                    </div>
                  )}

                  {diag.pca_2d && diag.labels_sample && (
                    <div className="hw3-card rounded-[16px] p-3">
                      <div className="hw3-screen rounded-[10px] p-3">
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
                            ...darkPlotBase,
                            title: {
                              text: "2D PCA Cluster / Anomaly Map",
                              font: { color: "#f8fafc", size: 14 },
                            },
                            xaxis: { ...darkPlotBase.xaxis, title: { text: "PC1" } },
                            yaxis: { ...darkPlotBase.yaxis, title: { text: "PC2" } },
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
              <section className="hw3-card rounded-[16px] p-6">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#c3c9d4] pb-4">
                  <div>
                    <h2 className="text-[17px] font-bold text-[#14171c]">
                      Live Prediction Playground
                    </h2>
                    <p className="text-[12px] italic text-[#525965]">
                      Single-row &amp; CSV batch inference via FastAPI
                    </p>
                  </div>

                  <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-[#bcc3cf] bg-white px-4 py-2 text-[12px] font-semibold text-[#14171c] transition hover:border-[#ff5a26]">
                    <Upload className="h-3.5 w-3.5 text-[#ff5a26]" />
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
                      <label className="block truncate text-[11.5px] font-bold uppercase tracking-wide text-[#424854]">
                        {col}
                      </label>
                      <input
                        type="text"
                        placeholder="Value (optional)"
                        value={formValues[col] ?? ""}
                        onChange={(e) => setFormValues({ ...formValues, [col]: e.target.value })}
                        className="mt-1 w-full rounded-lg border border-[#bcc3cf] bg-white px-3 py-1.5 text-[12.5px] font-medium text-[#14171c] focus:border-[#ff5a26] focus:outline-none"
                      />
                    </div>
                  ))}
                </div>

                <div className="mt-5 flex flex-wrap items-center gap-3">
                  <button
                    type="button"
                    disabled={predicting}
                    onClick={handlePredictSingle}
                    className="hw3-orange-cta inline-flex items-center gap-2 rounded-lg px-5 py-2.5 text-[13px] font-bold text-white transition active:scale-[0.99] disabled:opacity-60"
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
                      className="rounded-lg border border-[#bcc3cf] bg-white px-4 py-2.5 text-[12px] font-semibold text-[#14171c] transition hover:border-[#ff5a26]"
                    >
                      Fill Sample Row
                    </button>
                  )}
                </div>

                {predError && (
                  <p className="mt-3 rounded-lg bg-rose-100 px-3 py-2 text-xs font-semibold text-rose-800">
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
                      <div className="hw3-screen mt-5 space-y-4 rounded-xl p-5 text-white">
                        <div className="border-b border-white/10 pb-3">
                          <p className="text-[11px] font-bold uppercase tracking-wider text-[#ff8862]">
                            Decision Explanation
                          </p>
                          <p className="mt-1 text-[13.5px] leading-relaxed text-slate-200">
                            Model decided{" "}
                            <strong className="text-white">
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
                        </div>

                        <div className="grid gap-5 md:grid-cols-2">
                          <div>
                            <p className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                              Predicted Output
                            </p>
                            <p className="mt-1 text-[30px] font-bold text-white">
                              {String(singlePred.prediction)}
                            </p>
                            {singlePred.probabilities && (
                              <div className="mt-3 space-y-1 text-[12px]">
                                {Object.entries(singlePred.probabilities).map(([cls, prob]) => (
                                  <div key={cls} className="flex justify-between">
                                    <span className="text-slate-300">{cls}</span>
                                    <span className="font-bold text-white">
                                      {(prob * 100).toFixed(1)}%
                                    </span>
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>

                          {contribs.length > 0 && (
                            <div>
                              <p className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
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
                                        <span className="truncate pr-2 text-slate-200">
                                          {item.feature}
                                        </span>
                                        <span
                                          className={
                                            positive
                                              ? "font-bold text-emerald-400"
                                              : "font-bold text-rose-400"
                                          }
                                        >
                                          {positive
                                            ? `+${item.contribution}`
                                            : item.contribution}
                                        </span>
                                      </div>
                                      <div className="h-1 w-full overflow-hidden rounded-full bg-white/10">
                                        <div
                                          className={`h-full rounded-full ${
                                            positive ? "bg-emerald-400" : "bg-rose-400"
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
                    );
                  })()}

                {batchPred && (
                  <div className="mt-4 rounded-xl border border-emerald-400/50 bg-emerald-50 p-4 text-[12.5px] text-emerald-950">
                    <p className="font-bold">
                      Batch Prediction Complete: {batchPred.n_rows} rows scored
                    </p>
                    <p className="mt-1 italic">
                      First 10 predictions: {batchPred.predictions.slice(0, 10).join(", ")}
                    </p>
                  </div>
                )}
              </section>
            )}
          </>
        )}
      </div>
    </div>
  );
}
