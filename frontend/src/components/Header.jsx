import React from "react";
import { Database, Settings2, Upload } from "lucide-react";

export default function Header({ mode, dataset, apiBase, onOpenApiModal, onSelectUpload }) {
  const modeLabel =
    mode === "early_warning"
      ? "Demo Mode • Early-Warning (No Downstream Marks)"
      : "Benchmark Mode • Full-Feature (Includes G2)";

  const datasetLabel =
    dataset === "mat"
      ? "Dataset: Mathematics (395 students across 2 schools)"
      : "Dataset: Portuguese (649 students across 2 schools)";

  let apiLabel = "Connect Render API";
  let dotClass = "w-2 h-2 rounded-full bg-amber-500 animate-bounce";

  if (apiBase) {
    try {
      const u = new URL(apiBase);
      apiLabel = `API: ${u.hostname.replace(".onrender.com", "")}`;
    } catch {
      apiLabel = "API: Custom Render";
    }
    dotClass = "w-2 h-2 rounded-full bg-emerald-500 animate-pulse";
  } else if (
    window.location.hostname === "localhost" ||
    window.location.hostname === "127.0.0.1"
  ) {
    apiLabel = "API: Localhost (8000)";
    dotClass = "w-2 h-2 rounded-full bg-emerald-500";
  }

  return (
    <header className="bg-white border-b border-slate-200 px-8 py-3.5 flex items-center justify-between sticky top-0 z-10 shadow-sm">
      <div className="flex items-center gap-3 flex-wrap">
        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-blue-50 text-blue-700 border border-blue-200">
          <Database className="w-3.5 h-3.5" />
          <span>{modeLabel}</span>
        </span>
        <span className="text-xs text-slate-500">•</span>
        <span className="text-xs text-slate-500">{datasetLabel}</span>
      </div>

      <div className="flex items-center gap-2">
        <button
          onClick={onOpenApiModal}
          title="Configure Render Backend API URL"
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border border-slate-200 text-slate-700 hover:bg-slate-50 transition"
        >
          <span className={dotClass} />
          <span>{apiLabel}</span>
          <Settings2 className="w-3 h-3 text-slate-400" />
        </button>

        <button
          onClick={onSelectUpload}
          className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-semibold border border-slate-300 text-slate-700 hover:bg-slate-50 transition"
        >
          <Upload className="w-3.5 h-3.5 text-slate-500" />
          <span>Upload Data</span>
        </button>
      </div>
    </header>
  );
}
