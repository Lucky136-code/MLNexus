import { useEffect, useState } from "react";

interface AnalyzingOverlayProps {
  filename: string;
}

const ANALYSIS_STEPS = [
  "Parsing delimiters & schema...",
  "Inferring numeric, categorical & date types...",
  "Detecting duplicates, IDs & outlier bounds...",
  "Scanning target leakage & computing quality score...",
];

export function AnalyzingOverlay({ filename }: AnalyzingOverlayProps) {
  const [progress, setProgress] = useState(6);
  const [headIndex, setHeadIndex] = useState(0);

  const totalTicks = 48;

  useEffect(() => {
    const start = performance.now();
    let rafId = 0;

    const tick = (now: number) => {
      const elapsed = now - start;
      // Smoothly advance progress toward 96% while waiting for backend completion
      const nextPct = Math.min(96, Math.round(6 + 90 * (1 - Math.exp(-elapsed / 650))));
      setProgress(nextPct);
      setHeadIndex(Math.floor(elapsed / 38) % totalTicks);
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  const stepIdx = Math.min(
    ANALYSIS_STEPS.length - 1,
    Math.floor((progress / 100) * ANALYSIS_STEPS.length)
  );

  const cx = 92;
  const cy = 92;
  const rInner = 64;
  const rOuter = 78;
  const filledTicks = Math.round((progress / 100) * totalTicks);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#eef1f5]/90 p-6 backdrop-blur-md">
      <div className="flex w-full max-w-md flex-col items-center rounded-3xl border border-[#dfe4ec] bg-white px-8 py-10 text-center shadow-[0_24px_60px_rgba(15,23,42,0.12)]">
        {/* Circular Orange Vertical-Line Tick Animation */}
        <div className="relative flex h-[184px] w-[184px] items-center justify-center">
          <svg width="184" height="184" viewBox="0 0 184 184">
            {[...Array(totalTicks)].map((_, idx) => {
              const angle = (-90 + (idx * 360) / totalTicks) * (Math.PI / 180);
              const distFromHead = (headIndex - idx + totalTicks) % totalTicks;
              const inSweep = distFromHead < 10;
              const isFilled = idx < filledTicks;

              const tickOuter = inSweep ? rOuter + 3 : rOuter;
              const x1 = cx + rInner * Math.cos(angle);
              const y1 = cy + rInner * Math.sin(angle);
              const x2 = cx + tickOuter * Math.cos(angle);
              const y2 = cy + tickOuter * Math.sin(angle);

              let stroke = "#e2e6ed";
              let opacity = 1;
              if (inSweep) {
                stroke = "#ff5a26";
                opacity = 1 - distFromHead * 0.07;
              } else if (isFilled) {
                stroke = "#ff7e54";
                opacity = 0.72;
              }

              return (
                <line
                  key={idx}
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke={stroke}
                  strokeOpacity={opacity}
                  strokeWidth={inSweep ? "3" : "2.4"}
                  strokeLinecap="round"
                />
              );
            })}
          </svg>

          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className="text-[32px] font-semibold leading-none tracking-tight text-[#181a1c]">
              {progress}%
            </span>
            <span className="mt-1.5 text-[11px] font-medium uppercase tracking-[0.14em] text-[#ff5a26]">
              Analysing
            </span>
          </div>
        </div>

        <h2 className="mt-6 text-[18px] font-medium tracking-[-0.02em] text-[#181a1c]">
          Profiling {filename}
        </h2>
        <p className="mt-1.5 text-[13px] text-[#525860]">{ANALYSIS_STEPS[stepIdx]}</p>
      </div>
    </div>
  );
}
