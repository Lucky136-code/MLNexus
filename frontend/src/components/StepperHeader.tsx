import { GitBranch } from "lucide-react";

export type StudioStage = 0 | 1 | 2 | 3 | 4 | 5;

interface StepperHeaderProps {
  stage: StudioStage;
  onNavigate: (stage: StudioStage) => void;
  hasDataset: boolean;
  hasResults: boolean;
  backendHealthy: boolean | null;
}

const STEPS: { id: StudioStage; label: string }[] = [
  { id: 0, label: "Overview" },
  { id: 1, label: "Upload" },
  { id: 2, label: "Profile & Clean" },
  { id: 3, label: "Configure & Train" },
  { id: 4, label: "Leaderboard" },
  { id: 5, label: "XAI & Predict" },
];

export function StepperHeader({
  stage,
  onNavigate,
  hasDataset,
  hasResults,
  backendHealthy,
}: StepperHeaderProps) {
  const canVisit = (id: StudioStage) => {
    if (id === 0 || id === 1) return true;
    if (id === 2 || id === 3) return hasDataset;
    return hasResults;
  };

  return (
    <header className="sticky top-0 z-30 border-b border-[#e5e8ee] bg-[#f4f5f7]/95 backdrop-blur">
      <div className="mx-auto flex w-full max-w-[1440px] flex-wrap items-center justify-between gap-4 px-6 py-3">
        <button
          type="button"
          onClick={() => onNavigate(0)}
          className="flex items-center gap-2.5 text-left transition hover:opacity-80"
        >
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#181a1c] text-white">
            <GitBranch className="h-4 w-4 text-[#ff5a26]" />
          </div>
          <span className="text-[15px] font-semibold tracking-tight text-[#181a1c]">MLNexus</span>
        </button>

        <nav className="flex flex-wrap items-center gap-1 rounded-xl bg-[#e9ecf1]/70 p-1">
          {STEPS.map((s) => {
            const active = stage === s.id;
            const enabled = canVisit(s.id);
            return (
              <button
                key={s.id}
                type="button"
                disabled={!enabled}
                onClick={() => enabled && onNavigate(s.id)}
                className={`rounded-lg px-3.5 py-1.5 text-[12.5px] font-medium transition ${
                  active
                    ? "bg-white text-[#181a1c] shadow-sm"
                    : enabled
                    ? "text-[#525860] hover:text-[#181a1c]"
                    : "cursor-not-allowed text-[#a1a9b5]"
                }`}
              >
                {s.label}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-3 text-xs font-medium text-[#525860]">
          <span className="rounded-lg border border-[#e2e6ed] bg-white px-2.5 py-1 text-[11px] text-[#3f444c]">
            {backendHealthy === true
              ? "API Connected"
              : backendHealthy === false
              ? "API Offline"
              : "Checking API"}
          </span>
        </div>
      </div>
    </header>
  );
}
