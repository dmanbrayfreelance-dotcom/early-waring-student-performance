import React from "react";
import {
  LayoutGrid,
  Upload,
  Users,
  ClipboardList,
  Sparkles,
  Landmark,
  FlaskConical,
  ChevronRight,
  Shield,
  TrendingUp,
} from "lucide-react";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard", icon: LayoutGrid, showArrow: true },
  { id: "upload", label: "Upload Data", icon: Upload },
  { id: "risk-list", label: "Student Risk List", icon: Users },
  { id: "interventions", label: "Interventions", icon: ClipboardList },
  { id: "insights", label: "AI Insights", icon: Sparkles, badge: "SHAP", badgeClass: "bg-blue-950 text-blue-400 border-blue-800" },
  { id: "benchmarks", label: "School Comparison", icon: Landmark, badge: "ML", badgeClass: "bg-purple-950 text-purple-400 border-purple-800" },
  { id: "whatif", label: "What-If Simulator", icon: FlaskConical },
];

export default function Sidebar({
  activeView,
  onSelectView,
  mode,
  onChangeMode,
  dataset,
  onChangeDataset,
}) {
  return (
    <aside className="w-64 bg-sidebar flex-shrink-0 flex flex-col justify-between border-r border-slate-800 select-none z-20">
      <div className="p-5 flex flex-col flex-1 overflow-y-auto">
        {/* Brand Logo Header */}
        <div className="flex items-center gap-3 mb-8">
          <div className="w-9 h-9 rounded-lg bg-blue-600 flex items-center justify-center text-white font-bold text-lg shadow-sm">
            S
          </div>
          <span className="text-white font-bold text-lg tracking-tight">StudentSignals</span>
        </div>

        {/* Navigation Links */}
        <nav className="space-y-1.5 flex-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeView === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onSelectView(item.id)}
                className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-lg text-sm transition ${
                  isActive
                    ? "bg-slate-800 text-white font-semibold shadow-sm"
                    : "font-medium text-slate-400 hover:text-white hover:bg-slate-800"
                }`}
              >
                <div className="flex items-center gap-3">
                  <Icon className={`w-4 h-4 ${isActive ? "text-blue-500" : ""}`} />
                  <span>{item.label}</span>
                </div>
                {item.showArrow && isActive && <ChevronRight className="w-4 h-4 text-slate-400" />}
                {item.badge && (
                  <span className={`text-[10px] px-1.5 py-0.5 rounded font-bold border ${item.badgeClass}`}>
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Bottom Viewing Mode Controls */}
        <div className="pt-4 border-t border-slate-800">
          <div className="text-[11px] font-bold text-slate-400 uppercase tracking-wider mb-2">
            Viewing Mode
          </div>
          <div className="bg-slate-900 p-1 rounded-lg flex items-center gap-1 mb-2 border border-slate-800">
            <button
              onClick={() => onChangeMode("early_warning")}
              className={`flex-1 py-1.5 px-2 rounded-md text-xs font-semibold transition flex items-center justify-center gap-1 ${
                mode === "early_warning"
                  ? "bg-blue-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <Shield className="w-3 h-3" />
              <span>Early-Warn</span>
            </button>
            <button
              onClick={() => onChangeMode("full_feature")}
              className={`flex-1 py-1.5 px-2 rounded-md text-xs font-semibold transition flex items-center justify-center gap-1 ${
                mode === "full_feature"
                  ? "bg-blue-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              <TrendingUp className="w-3 h-3" />
              <span>Full-Bench</span>
            </button>
          </div>

          <div className="flex items-center justify-between text-xs text-slate-400 mt-2 px-1">
            <span>Cohort Dataset:</span>
            <select
              value={dataset}
              onChange={(e) => onChangeDataset(e.target.value)}
              className="bg-slate-800 text-slate-200 text-xs rounded px-2 py-1 border border-slate-700 outline-none"
            >
              <option value="mat">Mathematics</option>
              <option value="por">Portuguese</option>
            </select>
          </div>
          <p className="text-[11px] text-slate-500 mt-2 px-1">
            UCI Student Performance data • CV-selected models • SHAP
          </p>
        </div>
      </div>
    </aside>
  );
}
