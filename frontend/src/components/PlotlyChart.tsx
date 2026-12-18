import { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

interface PlotlyChartProps {
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  className?: string;
}

export function PlotlyChart({ data, layout, className = "w-full h-80" }: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout: Partial<Plotly.Layout> = {
      autosize: true,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#ffffff",
      font: { family: "Plus Jakarta Sans, system-ui, sans-serif", color: "#0f172a", size: 12 },
      margin: { t: 40, r: 24, b: 48, l: 56 },
      ...layout,
    };

    Plotly.react(el, data, mergedLayout, { responsive: true, displayModeBar: false });

    const observer = new ResizeObserver(() => {
      if (el) Plotly.Plots.resize(el);
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      Plotly.purge(el);
    };
  }, [data, layout]);

  return <div ref={containerRef} className={className} />;
}
