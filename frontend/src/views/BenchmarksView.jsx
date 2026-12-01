import React, { useState } from "react";

export default function BenchmarksView({ benchmarks }) {
  const [activeTab, setActiveTab] = useState("reg");

  const tabs = [
    { id: "reg", label: "Score Regression (Task A)" },
    { id: "bin", label: "Pass/Fail Classification (Task B)" },
    { id: "risk", label: "Multi-Tier Academic Risk (Task C)" },
  ];

  const regList = benchmarks?.regression || [];
  const binList = benchmarks?.binary || [];
  const riskList = benchmarks?.risk || [];
  // All values come from the saved evaluation files; missing values render as "—".
  const fmt = (v) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(3));
  const rowClass = (m) => (m.selected_by_cv ? "bg-blue-50/50 font-bold" : "");
  const nameCell = (m) => (
    <td className="px-4 py-2 text-slate-900">
      {m.model_name}
      {m.selected_by_cv && (
        <span className="ml-2 text-[10px] font-semibold text-blue-700 bg-blue-100 rounded px-1.5 py-0.5">
          Selected by CV (deployed)
        </span>
      )}
      {String(m.model_name || "").includes("Stacking") && !m.selected_by_cv && (
        <span className="ml-2 text-[10px] text-slate-400">(ensemble, for comparison)</span>
      )}
    </td>
  );

  return (
    <section className="space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">School Comparison &amp; Model Benchmark</h1>
        <p className="text-sm text-slate-500">
          Held-out test-split metrics for the 7 model families, a supplementary PyTorch network and the
          stacking ensemble ({benchmarks?.n_test ?? "—"} test students). {benchmarks?.notes}
        </p>
      </div>

      <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-6">
        <div className="flex items-center gap-4 border-b border-slate-200 pb-3 flex-wrap">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`text-xs pb-2 transition ${
                activeTab === tab.id
                  ? "font-bold text-blue-600 border-b-2 border-blue-600"
                  : "font-semibold text-slate-500 hover:text-slate-800"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="overflow-x-auto">
          {activeTab === "reg" && (
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 font-semibold uppercase">
                <tr>
                  <th className="px-4 py-2.5">Model Family</th>
                  <th className="px-4 py-2.5">RMSE (Lower is Better)</th>
                  <th className="px-4 py-2.5">MAE</th>
                  <th className="px-4 py-2.5">R² (Variance Explained)</th>
                  <th className="px-4 py-2.5">CV RMSE (train, 5-fold)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-medium">
                {regList.map((m) => (
                  <tr
                    key={m.model_name}
                    className={rowClass(m)}
                  >
                    {nameCell(m)}
                    <td className="px-4 py-2">{fmt(m.RMSE)}</td>
                    <td className="px-4 py-2">{fmt(m.MAE)}</td>
                    <td className="px-4 py-2 text-emerald-600">{fmt(m.R2)}</td>
                    <td className="px-4 py-2">{m.cv_score === null || m.cv_score === undefined ? "—" : fmt(-m.cv_score)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {activeTab === "bin" && (
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 font-semibold uppercase">
                <tr>
                  <th className="px-4 py-2.5">Model Family</th>
                  <th className="px-4 py-2.5">Accuracy</th>
                  <th className="px-4 py-2.5">Precision</th>
                  <th className="px-4 py-2.5">Recall (Pass)</th>
                  <th className="px-4 py-2.5">F1-Score</th>
                  <th className="px-4 py-2.5">Fail Recall</th>
                  <th className="px-4 py-2.5">ROC-AUC</th>
                  <th className="px-4 py-2.5">PR-AUC (Fail)</th>
                  <th className="px-4 py-2.5">CV ROC-AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-medium">
                {binList.map((m) => (
                  <tr
                    key={m.model_name}
                    className={rowClass(m)}
                  >
                    {nameCell(m)}
                    <td className="px-4 py-2">{fmt(m.Accuracy)}</td>
                    <td className="px-4 py-2">{fmt(m.Precision)}</td>
                    <td className="px-4 py-2">{fmt(m.Recall)}</td>
                    <td className="px-4 py-2 font-bold text-blue-600">{fmt(m.F1)}</td>
                    <td className="px-4 py-2 font-bold text-red-600">{fmt(m.Fail_Recall)}</td>
                    <td className="px-4 py-2 text-emerald-600">{fmt(m.ROC_AUC)}</td>
                    <td className="px-4 py-2">{fmt(m.PR_AUC_Fail)}</td>
                    <td className="px-4 py-2">{fmt(m.cv_score)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {activeTab === "risk" && (
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-500 font-semibold uppercase">
                <tr>
                  <th className="px-4 py-2.5">Model Family</th>
                  <th className="px-4 py-2.5">Accuracy</th>
                  <th className="px-4 py-2.5">Macro-F1 (Imbalance Sensitive)</th>
                  <th className="px-4 py-2.5">Weighted-F1</th>
                  <th className="px-4 py-2.5">High-Risk Recall</th>
                  <th className="px-4 py-2.5">ROC-AUC (OvR)</th>
                  <th className="px-4 py-2.5">CV Macro-F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-medium">
                {riskList.map((m) => (
                  <tr
                    key={m.model_name}
                    className={rowClass(m)}
                  >
                    {nameCell(m)}
                    <td className="px-4 py-2">{fmt(m.Accuracy)}</td>
                    <td className="px-4 py-2 font-bold text-blue-600">{fmt(m.Macro_F1)}</td>
                    <td className="px-4 py-2">{fmt(m.Weighted_F1)}</td>
                    <td className="px-4 py-2 font-bold text-red-600">{fmt(m.High_Risk_Recall)}</td>
                    <td className="px-4 py-2 text-emerald-600">{fmt(m.Multiclass_ROC_AUC)}</td>
                    <td className="px-4 py-2">{fmt(m.cv_score)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </section>
  );
}
