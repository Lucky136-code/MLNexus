import { useState } from "react";
import {
  Activity,
  ChevronDown,
  Cpu,
  Database,
  FileSpreadsheet,
  GitBranch,
  Search,
  ShieldCheck,
  Sparkles,
  Terminal,
} from "lucide-react";
import mlnBg from "../assets/MLNBackground.png";
import type { DatasetSummary } from "../types/automl";
import { UploadStage } from "./UploadStage";

interface LandingPageProps {
  backendHealthy: boolean | null;
  recentDatasets: DatasetSummary[];
  onQuickUpload: (file: File) => Promise<void>;
  onSelectDataset: (datasetId: string) => Promise<void>;
  loading: boolean;
  error: string | null;
}

const ENGINE_MODES = [
  {
    id: "classification",
    label: "CLASSIFICATION",
  },
  {
    id: "regression",
    label: "REGRESSION",
  },
  {
    id: "unsupervised",
    label: "CLUSTERING & ANOMALY",
  },
  {
    id: "explainability",
    label: "EXPLAINABLE AI",
  },
] as const;

const ORANGE_TRACES = [
  { id: "l1", d: "M 446 239 L 498 292 L 498 370 L 530 403 L 636 403", dur: "2.4s", begin: "0s" },
  { id: "l2", d: "M 446 410 L 494 410 L 520 427 L 636 427", dur: "2.1s", begin: "0.4s" },
  { id: "l3", d: "M 446 623 L 498 571 L 498 489 L 532 455 L 636 455", dur: "2.5s", begin: "0.8s" },
  { id: "r1", d: "M 1038 412 L 1142 412 L 1178 376 L 1178 298 L 1236 240", dur: "2.4s", begin: "0.9s" },
  { id: "r2", d: "M 1038 434 L 1152 434 L 1180 461 L 1236 461", dur: "2.1s", begin: "1.2s" },
  { id: "r3", d: "M 1038 456 L 1142 456 L 1178 492 L 1178 568 L 1236 626", dur: "2.5s", begin: "1.5s" },
] as const;

export function LandingPage({
  backendHealthy,
  recentDatasets,
  onQuickUpload,
  onSelectDataset,
  loading,
  error,
}: LandingPageProps) {
  const [modeIndex, setModeIndex] = useState(0);
  const activeMode = ENGINE_MODES[modeIndex];

  const cycleMode = (delta: number) => {
    setModeIndex((prev) => (prev + delta + ENGINE_MODES.length) % ENGINE_MODES.length);
  };

  const scrollToUpload = () => {
    document.getElementById("upload-workspace")?.scrollIntoView({ behavior: "smooth" });
  };

  return (
    <div className="min-h-screen w-full overflow-x-hidden bg-[#d7dce3] select-none">
      {/* SECTION 1: FULL-SCREEN HARDWARE CHASSIS HERO */}
      <section className="relative flex h-screen w-full items-center justify-center overflow-hidden">
        {/* Top-Right Subtle API Status Dot */}
        <div className="absolute right-5 top-4 z-30 flex items-center">
          <span
            title={
              backendHealthy === true
                ? "FastAPI Backend Connected"
                : backendHealthy === false
                ? "FastAPI Backend Offline"
                : "Checking Backend API"
            }
            className={`h-2.5 w-2.5 rounded-full transition-colors duration-500 ${
              backendHealthy === true
                ? "bg-emerald-500 shadow-[0_0_10px_#10b981]"
                : backendHealthy === false
                ? "bg-[#ff5a26] shadow-[0_0_10px_#ff5a26]"
                : "bg-amber-400"
            }`}
          />
        </div>

        {/* Aspect-locked full-bleed stage */}
        <div
          className="relative shrink-0 overflow-hidden"
          style={{
            width: "max(100vw, calc(100vh * 1672 / 941))",
            height: "max(100vh, calc(100vw * 941 / 1672))",
          }}
        >
          <img
            src={mlnBg}
            alt="MLNexus AutoML Hardware Chassis"
            draggable={false}
            className="pointer-events-none absolute inset-0 h-full w-full object-fill"
          />

          {/* ML NEXUS inside top-left recessed plate above the 4 dark slots */}
          <div
            className="pointer-events-none absolute z-10 flex items-center gap-2.5"
            style={{ left: "2.2%", top: "8.9%", width: "13.2%", height: "4.3%" }}
          >
            <GitBranch className="h-4 w-4 shrink-0 text-[#333840]" />
            <span className="font-condensed text-[clamp(14px,1.25vw,21px)] font-medium tracking-[0.08em] text-[#2c3036]">
              ML NEXUS
            </span>
          </div>

          {/* Animated Liquid Energy Pulses Along Orange PCB Lines */}
          <svg
            className="pointer-events-none absolute inset-0 z-[5] h-full w-full"
            viewBox="0 0 1672 941"
            preserveAspectRatio="none"
          >
            <defs>
              <filter id="trace-pulse-glow" x="-40%" y="-40%" width="180%" height="180%">
                <feGaussianBlur stdDeviation="4" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>

            <g fill="none" strokeLinecap="round" strokeLinejoin="round">
              {ORANGE_TRACES.map((tr) => (
                <g key={tr.id}>
                  <path
                    d={tr.d}
                    stroke="#ffd2b8"
                    strokeWidth="3"
                    opacity="0.85"
                    className="pcb-liquid"
                    style={{ animationDuration: tr.dur, animationDelay: tr.begin }}
                    filter="url(#trace-pulse-glow)"
                  />
                  <circle r="4.2" fill="#fff7ed" filter="url(#trace-pulse-glow)">
                    <animateMotion dur={tr.dur} begin={tr.begin} repeatCount="indefinite" path={tr.d} />
                  </circle>
                </g>
              ))}
            </g>
          </svg>

          {/* LEFT WORKFLOW MODULES (01 -> 02 -> 03) */}
          {[
            {
              step: "01",
              title: "UPLOAD & PROFILE",
              sub: "CSV · TSV · EXCEL · 0–100",
              iconTop: "18.70%",
              iconLeft: "16.51%",
              labelTop: "28.3%",
              IconA: FileSpreadsheet,
              IconB: Activity,
            },
            {
              step: "02",
              title: "DATA CLEANING",
              sub: "DEDUPLICATE · AUDIT DIFF",
              iconTop: "38.58%",
              iconLeft: "16.45%",
              labelTop: "48.2%",
              IconA: Search,
              IconB: Database,
            },
            {
              step: "03",
              title: "FEATURE PIPELINE",
              sub: "SPLIT · IMPUTE · IQR CLIP",
              iconTop: "58.55%",
              iconLeft: "16.45%",
              labelTop: "68.1%",
              IconA: ShieldCheck,
              IconB: Sparkles,
            },
          ].map((mod) => {
            const IconA = mod.IconA;
            const IconB = mod.IconB;
            return (
              <div key={mod.step}>
                <div
                  className="pointer-events-none absolute z-10 flex items-center justify-around px-1.5 text-slate-300"
                  style={{ left: mod.iconLeft, top: mod.iconTop, width: "5.80%", height: "3.65%" }}
                >
                  <IconA className="h-3.5 w-3.5 text-slate-200" />
                  <span className="h-3 w-[1px] bg-slate-600/80" />
                  <IconB className="h-3.5 w-3.5 text-slate-300" />
                </div>

                <div
                  className="pointer-events-none absolute z-10"
                  style={{ left: "16.4%", top: mod.labelTop, width: "8.8%" }}
                >
                  <p className="font-hw-mono text-[9px] font-medium text-[#ff5a26]">{mod.step}</p>
                  <p className="font-hw-mono text-[10.5px] leading-tight tracking-[0.03em] text-[#3f444b]">
                    {mod.title}
                  </p>
                  <p className="font-hw-mono mt-0.5 text-[8px] tracking-tight text-[#767e88]">
                    {mod.sub}
                  </p>
                </div>
              </div>
            );
          })}

          {/* CENTER MODULE: THE AUTOML ENGINE */}
          <div
            className="pointer-events-none absolute z-10 flex items-start justify-between"
            style={{ left: "40.5%", top: "29.0%", width: "19.5%" }}
          >
            <h1 className="font-condensed text-[clamp(22px,2.2vw,38px)] font-medium uppercase leading-[1.04] tracking-[0.03em] text-[#2e3136]">
              THE AUTOML
              <br />
              ENGINE
            </h1>
            <div className="hw-keycap mt-0.5 flex h-11 w-11 shrink-0 rotate-45 items-center justify-center rounded-xl">
              <Cpu className="-rotate-45 h-4 w-4 text-[#4a5058]" />
            </div>
          </div>

          <p
            className="pointer-events-none absolute z-10 text-[clamp(11px,0.85vw,13.5px)] font-normal leading-[1.55] tracking-[-0.01em] text-[#525860]"
            style={{ left: "40.5%", top: "49.2%", width: "19.4%" }}
          >
            The only zero-leakage compute platform your raw tabular datasets need.
          </p>

          {/* Interactive < [ MODE LCD ] > Bar */}
          <button
            type="button"
            aria-label="Previous ML mode"
            onClick={() => cycleMode(-1)}
            className="absolute z-20 cursor-pointer rounded transition hover:bg-black/5 active:scale-95"
            style={{ left: "39.8%", top: "60.8%", width: "2.8%", height: "7.3%" }}
          />

          <div
            className="hw-lcd pointer-events-none absolute z-10 flex items-center justify-center overflow-hidden rounded-[3px] px-2 text-center"
            style={{ left: "42.7%", top: "61.4%", width: "15.1%", height: "6.1%" }}
          >
            <span
              key={activeMode.id}
              className="lcd-animate font-hw-mono text-[clamp(9.5px,0.75vw,13px)] font-normal tracking-[0.14em] text-[#cfd5dc]"
            >
              {activeMode.label}
            </span>
          </div>

          <button
            type="button"
            aria-label="Next ML mode"
            onClick={() => cycleMode(1)}
            className="absolute z-20 cursor-pointer rounded transition hover:bg-black/5 active:scale-95"
            style={{ left: "58.0%", top: "60.8%", width: "2.8%", height: "7.3%" }}
          />

          {/* RIGHT WORKFLOW OUTPUT BAYS (05 -> 06 -> 07) */}
          {[
            {
              title: "05 · LEADERBOARD",
              slot: "optuna · slot 01",
              textLeft: "78.7%",
              textTop: "19.0%",
              textWidth: "6.9%",
              iconLeft: "85.89%",
              iconTop: "18.92%",
              iconWidth: "6.90%",
            },
            {
              title: "06 · XAI & SHAP",
              slot: "diagnostics · slot 02",
              textLeft: "78.7%",
              textTop: "43.9%",
              textWidth: "6.9%",
              iconLeft: "85.89%",
              iconTop: "43.78%",
              iconWidth: "6.90%",
            },
            {
              title: "07 · MODEL & API",
              slot: "fastapi · slot 03",
              textLeft: "83.3%",
              textTop: "61.1%",
              textWidth: "6.8%",
              iconLeft: "90.37%",
              iconTop: "61.00%",
              iconWidth: "6.42%",
            },
          ].map((bay) => (
            <div key={bay.title}>
              <div
                className="pointer-events-none absolute z-10"
                style={{ left: bay.textLeft, top: bay.textTop, width: bay.textWidth }}
              >
                <p className="font-hw-mono text-[8.5px] font-normal leading-tight tracking-[0.01em] text-[#3a3f46]">
                  {bay.title}
                </p>
                <p className="font-hw-mono mt-0.5 text-[7.2px] text-[#7c848e]">{bay.slot}</p>
              </div>

              <div
                className="pointer-events-none absolute z-10 flex items-center justify-around px-1.5 text-slate-300"
                style={{
                  left: bay.iconLeft,
                  top: bay.iconTop,
                  width: bay.iconWidth,
                  height: "3.55%",
                }}
              >
                <ShieldCheck className="h-3 w-3 text-slate-300" />
                <Database className="h-3 w-3 text-slate-300" />
                <Terminal className="h-3 w-3 text-slate-300" />
              </div>
            </div>
          ))}
        </div>

        {/* Subtle Scroll Indicator */}
        <button
          type="button"
          onClick={scrollToUpload}
          aria-label="Scroll down to upload dataset"
          className="hw-keycap absolute bottom-4 left-1/2 z-30 flex -translate-x-1/2 items-center gap-1.5 rounded-full px-3.5 py-1.5 font-hw-mono text-[10px] tracking-[0.14em] text-[#454b52] transition hover:text-[#ff5a26]"
        >
          <span>SCROLL TO UPLOAD</span>
          <ChevronDown className="h-3.5 w-3.5 animate-bounce text-[#ff5a26]" />
        </button>
      </section>

      {/* SECTION 2: DATASET UPLOAD WORKSPACE (BELOW THE FOLD) */}
      <section id="upload-workspace" className="w-full">
        <UploadStage
          recentDatasets={recentDatasets}
          onUploadFile={onQuickUpload}
          onSelectExisting={onSelectDataset}
          loading={loading}
          error={error}
        />
      </section>
    </div>
  );
}
