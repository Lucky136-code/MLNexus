import { useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { ArrowLeft, CloudUpload, Database, Loader2 } from "lucide-react";
import bg2 from "../assets/Background2.png";
import type { DatasetSummary } from "../types/automl";

interface UploadStageProps {
  recentDatasets: DatasetSummary[];
  onUploadFile: (file: File) => Promise<void>;
  onSelectExisting: (datasetId: string) => Promise<void>;
  onBack?: () => void;
  loading: boolean;
  error: string | null;
}

export function UploadStage({
  recentDatasets,
  onUploadFile,
  onSelectExisting,
  onBack,
  loading,
  error,
}: UploadStageProps) {
  const [dragActive, setDragActive] = useState(false);
  const [screenMode, setScreenMode] = useState<"upload" | "saved">("upload");
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    await onUploadFile(files[0]);
  };

  const onDrop = async (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    await handleFiles(e.dataTransfer.files);
  };

  const onChange = async (e: ChangeEvent<HTMLInputElement>) => {
    await handleFiles(e.target.files);
    e.target.value = "";
  };

  const openFilePicker = () => {
    if (!loading) fileInputRef.current?.click();
  };

  const toggleScreen = () => {
    setScreenMode((prev) => (prev === "upload" ? "saved" : "upload"));
  };

  return (
    <div
      className="relative flex h-screen w-full items-center justify-center overflow-hidden select-none"
      style={{
        backgroundColor: "#464950",
        containerType: "size",
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept=".csv,.tsv,.xlsx,.xls"
        className="hidden"
        disabled={loading}
        onChange={onChange}
      />

      {/* Top Corners + Centered Title pinned to viewport so they never crop on widescreen */}
      <div className="absolute left-6 top-5 z-30 text-[clamp(10px,0.85vw,13px)] leading-tight text-slate-300">
        {onBack && (
          <button
            type="button"
            onClick={onBack}
            className="mb-1.5 inline-flex items-center gap-1 rounded-full border border-white/15 bg-black/30 px-2.5 py-0.5 text-[11px] font-medium text-slate-200 transition hover:border-[#ff5a26] hover:text-white"
          >
            <ArrowLeft className="h-3 w-3 text-[#ff5a26]" />
            Back to Overview
          </button>
        )}
        <p className="pointer-events-none font-medium text-white">MLNexus</p>
        <p className="pointer-events-none text-slate-300/80">Ingestion Unit</p>
      </div>

      <div className="pointer-events-none absolute right-6 top-5 z-30 text-right text-[clamp(10px,0.85vw,13px)] leading-tight text-slate-300">
        <p className="text-slate-300/90">CSV · TSV · MS Excel</p>
        <p className="text-slate-400">Big Data up to 250MB</p>
      </div>

      <div className="pointer-events-none absolute inset-x-0 top-5 z-30 flex flex-col items-center text-center">
        <span className="text-[clamp(9px,0.72vw,11px)] font-medium uppercase tracking-[0.2em] text-slate-300/85">
          HOW THE PIPELINE WORKS
        </span>
        <h1 className="mt-1 text-[clamp(24px,3vw,44px)] font-normal leading-none tracking-[-0.03em] text-white drop-shadow">
          Upload Dataset
        </h1>
      </div>

      {/* Full-bleed aspect-locked cover stage aligned 1:1 with Background2.png (1585x992) — zero side boundaries */}
      <div
        className="relative shrink-0"
        style={{
          width: "max(100cqw, calc(100cqh * 1585 / 992))",
          height: "max(100cqh, calc(100cqw * 992 / 1585))",
        }}
      >
        <img
          src={bg2}
          alt="MLNexus Data Ingestion Console"
          draggable={false}
          className="pointer-events-none absolute inset-0 h-full w-full object-fill"
        />

        {/* LEFT WORKFLOW STEP CARTRIDGES (1, 2, 3 inside the embossed square boxes) */}
        {[
          {
            num: "1",
            squareTop: "29.54%",
            title: "Ingest & Profile",
            desc: "CSV, TSV or Excel up to 250MB",
            top: "33.5%",
          },
          {
            num: "2",
            squareTop: "45.56%",
            title: "Auto / HITL Clean",
            desc: "Nulls, duplicates & ID leakage fixed",
            top: "49.4%",
          },
          {
            num: "3",
            squareTop: "62.60%",
            title: "Feature Pipeline",
            desc: "Split-first impute & scaling in CV",
            top: "66.3%",
          },
        ].map((item) => (
          <div key={item.num}>
            {/* Step number centered inside each carved square box */}
            <div
              className="pointer-events-none absolute z-10 flex items-center justify-center"
              style={{
                left: "9.97%",
                top: item.squareTop,
                width: "1.83%",
                height: "3.02%",
              }}
            >
              <span className="font-mono text-[clamp(10px,0.88vw,13px)] font-semibold leading-none text-[#1e2228]">
                {item.num}
              </span>
            </div>

            <div
              className="pointer-events-none absolute z-10 flex flex-col justify-center px-1"
              style={{
                left: "9.8%",
                top: item.top,
                width: "18.8%",
                height: "4.8%",
              }}
            >
              <p className="truncate text-[clamp(10px,0.92vw,13.5px)] font-medium leading-tight tracking-[-0.01em] text-[#1e2228]">
                {item.title}
              </p>
              <p className="mt-0.5 truncate text-[clamp(8px,0.66vw,10px)] leading-tight text-[#5b626c]">
                {item.desc}
              </p>
            </div>
          </div>
        ))}

        {/* RIGHT WORKFLOW STEP CARTRIDGES (4 -> 5 -> 6) */}
        <div
          className="pointer-events-none absolute z-10 flex items-center"
          style={{ left: "72.8%", top: "26.1%", width: "11.2%", height: "4.2%" }}
        >
          <p className="truncate text-[clamp(9px,0.78vw,11.5px)] font-medium text-[#1e2228]">
            4. Select Algorithms
          </p>
        </div>

        <div
          className="pointer-events-none absolute z-10 flex items-center"
          style={{ left: "67.8%", top: "47.8%", width: "11.2%", height: "4.0%" }}
        >
          <p className="truncate text-[clamp(9px,0.78vw,11.5px)] font-medium text-[#1e2228]">
            5. Train &amp; CV Tune
          </p>
        </div>

        <div
          className="pointer-events-none absolute z-10 flex items-center"
          style={{ left: "67.8%", top: "60.5%", width: "11.2%", height: "4.1%" }}
        >
          <p className="truncate text-[clamp(9px,0.78vw,11.5px)] font-medium text-[#1e2228]">
            6. XAI &amp; Use API
          </p>
        </div>

        {/* CENTER DARK DISPLAY SCREEN (INTERACTIVE UPLOAD / SAVED DATASETS) */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={onDrop}
          className={`absolute z-20 flex flex-col justify-between overflow-hidden rounded-md p-3 text-white transition ${
            dragActive ? "ring-2 ring-[#ff5a26] bg-[#ff5a26]/10" : ""
          }`}
          style={{
            left: "39.25%",
            top: "25.4%",
            width: "20.85%",
            height: "31.8%",
          }}
        >
          {/* Screen Top Bar */}
          <div className="flex items-center justify-between gap-2 text-[clamp(8px,0.68vw,10px)] text-slate-300">
            <span className="truncate rounded border border-white/15 bg-white/5 px-1.5 py-0.5 font-medium text-white">
              {screenMode === "upload" ? "UPLOAD MODE" : "SQLITE DB"}
            </span>
            <button
              type="button"
              onClick={toggleScreen}
              className="shrink-0 text-slate-300 underline decoration-white/30 underline-offset-2 hover:text-[#ff7c52]"
            >
              {screenMode === "upload"
                ? `Saved (${recentDatasets.length})`
                : "Upload File"}
            </button>
          </div>

          {/* Screen Center Content */}
          {screenMode === "upload" ? (
            <div
              onClick={openFilePicker}
              className="mt-1.5 flex flex-1 cursor-pointer flex-col items-center justify-center rounded-md border border-dashed border-white/20 bg-white/[0.03] px-2.5 py-2 text-center transition hover:border-[#ff5a26]/80 hover:bg-white/[0.06]"
            >
              {loading ? (
                <Loader2 className="h-5 w-5 animate-spin text-[#ff5a26]" />
              ) : (
                <CloudUpload className="h-5 w-5 text-[#ff5a26]" />
              )}
              <p className="mt-1.5 text-[clamp(11px,1.05vw,15px)] font-medium text-white">
                {loading ? "Uploading & Profiling..." : "Drop dataset here"}
              </p>
              <p className="mt-0.5 text-[clamp(8.5px,0.66vw,10.5px)] text-slate-300/80">
                CSV, TSV, XLSX · Up to 250MB
              </p>
              <button
                type="button"
                disabled={loading}
                onClick={(e) => {
                  e.stopPropagation();
                  openFilePicker();
                }}
                className="mt-2 rounded-full bg-[#ff5a26] px-3.5 py-1 text-[clamp(9px,0.72vw,11px)] font-medium text-white shadow-sm transition hover:bg-[#e84b1a] disabled:opacity-60"
              >
                Browse File
              </button>
            </div>
          ) : (
            <div className="flex flex-1 flex-col overflow-hidden py-1.5">
              <div className="mb-1.5 flex items-center gap-1.5 text-[10.5px] font-medium text-slate-200">
                <Database className="h-3.5 w-3.5 text-[#ff5a26]" />
                <span>Select Saved Dataset</span>
              </div>
              {recentDatasets.length === 0 ? (
                <p className="my-auto text-center text-[10.5px] text-slate-400">
                  No saved datasets yet.
                </p>
              ) : (
                <ul className="flex-1 space-y-1.5 overflow-y-auto pr-1">
                  {recentDatasets.map((ds) => (
                    <li key={ds.id}>
                      <button
                        type="button"
                        disabled={loading}
                        onClick={() => onSelectExisting(ds.id)}
                        className="flex w-full items-center justify-between rounded-md border border-white/10 bg-white/5 px-2 py-1.5 text-left transition hover:border-[#ff5a26] hover:bg-white/10"
                      >
                        <div className="min-w-0">
                          <p className="truncate text-[10.5px] font-medium text-white">
                            {ds.filename}
                          </p>
                          <p className="text-[9px] text-slate-400">
                            {ds.n_rows} rows · {ds.n_cols} cols
                          </p>
                        </div>
                        <span className="ml-2 shrink-0 text-[10px] font-semibold text-[#ff7c52]">
                          {ds.quality_score}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>

        {/* Circular < and > Buttons Below Center Screen */}
        <button
          type="button"
          aria-label="Toggle upload or saved datasets"
          onClick={toggleScreen}
          className="absolute z-20 cursor-pointer rounded-full focus:outline-none active:scale-95"
          style={{ left: "40.25%", top: "63.85%", width: "5.4%", height: "9.1%" }}
        />

        <button
          type="button"
          aria-label="Toggle upload or saved datasets"
          onClick={toggleScreen}
          className="absolute z-20 cursor-pointer rounded-full focus:outline-none active:scale-95"
          style={{ left: "53.50%", top: "63.85%", width: "5.4%", height: "9.1%" }}
        />
      </div>

      {error && (
        <div className="absolute bottom-11 left-1/2 z-30 -translate-x-1/2 rounded-full border border-rose-400/50 bg-rose-950/90 px-4 py-1 text-xs font-medium text-rose-200 shadow">
          {error}
        </div>
      )}

      {/* Bottom Tagline pinned cleanly to viewport */}
      <p className="pointer-events-none absolute inset-x-0 bottom-4 z-30 text-center text-[clamp(11px,0.92vw,13.5px)] font-normal text-slate-200/90">
        From raw defective datasets to explainable, deployable ML in one pipeline.
      </p>
    </div>
  );
}
