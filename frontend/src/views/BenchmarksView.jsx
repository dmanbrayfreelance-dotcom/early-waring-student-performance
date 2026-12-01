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

  return (
    <section className="space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">School Comparison &amp; Model Benchmark</h1>
        <p className="text-sm text-slate-500">
          Empirical comparison across 7 model families and Stacking Ensembles on the test split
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
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-medium">
                {regList.map((m) => (
                  <tr
                    key={m.model_name}
                    className={m.model_name?.includes("Stacking") ? "bg-blue-50/50 font-bold" : ""}
                  >
                    <td className="px-4 py-2 text-slate-900">{m.model_name}</td>
                    <td className="px-4 py-2">{(m.RMSE || 0).toFixed(3)}</td>
                    <td className="px-4 py-2">{(m.MAE || 0).toFixed(3)}</td>
                    <td className="px-4 py-2 text-emerald-600">{(m.R2 || 0).toFixed(3)}</td>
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
                  <th className="px-4 py-2.5">Recall</th>
                  <th className="px-4 py-2.5">F1-Score</th>
                  <th className="px-4 py-2.5">ROC-AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-medium">
                {binList.map((m) => (
                  <tr
                    key={m.model_name}
                    className={m.model_name?.includes("Stacking") ? "bg-blue-50/50 font-bold" : ""}
                  >
                    <td className="px-4 py-2 text-slate-900">{m.model_name}</td>
                    <td className="px-4 py-2">{(m.Accuracy || 0).toFixed(3)}</td>
                    <td className="px-4 py-2">{(m.Precision || 0).toFixed(3)}</td>
                    <td className="px-4 py-2">{(m.Recall || 0).toFixed(3)}</td>
                    <td className="px-4 py-2 font-bold text-blue-600">{(m.F1 || 0).toFixed(3)}</td>
                    <td className="px-4 py-2 text-emerald-600">{(m.ROC_AUC || 0).toFixed(3)}</td>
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
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-medium">
                {riskList.map((m) => (
                  <tr
                    key={m.model_name}
                    className={m.model_name?.includes("Stacking") ? "bg-blue-50/50 font-bold" : ""}
                  >
                    <td className="px-4 py-2 text-slate-900">{m.model_name}</td>
                    <td className="px-4 py-2">{(m.Accuracy || 0).toFixed(3)}</td>
                    <td className="px-4 py-2 font-bold text-blue-600">
                      {(m.Macro_F1 || 0).toFixed(3)}
                    </td>
                    <td className="px-4 py-2">{(m.Weighted_F1 || 0).toFixed(3)}</td>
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
