import React, { useMemo } from "react";
import ApexChart from "../components/ApexChart";

export default function InsightsView({ insights }) {
  // Genuine SHAP payload from /api/ai-insights; no fabricated defaults when it is unavailable.
  const available = insights?.status === "available";
  const features = available ? insights.feature_importance || [] : [];
  const groups = available ? insights.feature_groups || [] : [];

  const topFeats = useMemo(() => features.slice(0, 10).reverse(), [features]);

  const globalShapOptions = useMemo(
    () => ({
      chart: { toolbar: { show: false } },
      plotOptions: {
        bar: {
          horizontal: true,
          borderRadius: 4,
          barHeight: "60%",
        },
      },
      colors: ["#2563eb"],
      xaxis: {
        categories: topFeats.map((f) => f.feature),
        labels: { style: { colors: "#64748b", fontSize: "10px" } },
      },
      yaxis: {
        labels: { style: { colors: "#334155", fontSize: "11px", fontWeight: 500 } },
      },
      grid: { borderColor: "#f1f5f9" },
      dataLabels: { enabled: false },
    }),
    [topFeats]
  );

  const globalShapSeries = useMemo(
    () => [
      {
        name: "Mean |SHAP|",
        data: topFeats.map((f) => parseFloat((f.importance || 0).toFixed(3))),
      },
    ],
    [topFeats]
  );

  const elementsOptions = useMemo(
    () => ({
      labels: groups.map((g) => g.label),
      colors: ["#2563eb", "#8b5cf6", "#10b981"],
      legend: { position: "bottom", labels: { colors: "#64748b" } },
      dataLabels: { enabled: false },
      plotOptions: {
        pie: {
          donut: { size: "65%" },
        },
      },
    }),
    [groups]
  );

  const elementsSeries = useMemo(() => groups.map((g) => g.percentage), [groups]);

  return (
    <section className="space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">AI Insights &amp; Explainability</h1>
        <p className="text-sm text-slate-500">
          Global SHAP feature importance of the deployed High-Risk model and its share by feature group
        </p>
        {available ? (
          <p className="text-xs text-slate-400 mt-1">
            {insights.method} &middot; model: {insights.model_name} &middot; target: {insights.target_class} (
            {insights.output_space_label}) &middot; {insights.importance_definition}
          </p>
        ) : (
          <p className="text-xs text-amber-600 mt-1">
            SHAP explanation unavailable{insights?.reason ? `: ${insights.reason}` : "."}
          </p>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">
            Global SHAP Feature Importance (High Risk)
          </h3>
          <div className="h-80">
            {topFeats.length > 0 && (
              <ApexChart
                options={globalShapOptions}
                series={globalShapSeries}
                type="bar"
                height={300}
              />
            )}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4">
          <h3 className="text-sm font-semibold text-slate-800">
            Share of SHAP Attribution by Feature Group
          </h3>
          <p className="text-xs text-slate-500 leading-relaxed">
            {available ? insights.group_notes : "No group attribution available."}
          </p>
          <div className="h-64 flex items-center justify-center">
            {groups.length > 0 && (
              <ApexChart
                options={elementsOptions}
                series={elementsSeries}
                type="donut"
                height={240}
              />
            )}
          </div>
        </div>
      </div>

      {/* Data-backed takeaways: observed fail rates computed by the backend from the selected dataset */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {(insights?.data_facts || []).map((f, i) => (
          <div key={f.id} className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
            <div className={`text-xs font-bold uppercase mb-1 ${["text-blue-600", "text-amber-600", "text-emerald-600"][i % 3]}`}>
              {i + 1}. {f.title}
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">{f.statement}</p>
            <p className="text-[10px] text-slate-400 mt-2">Population: {f.population}.</p>
          </div>
        ))}
      </div>
      {insights?.data_facts_note && (
        <p className="text-[11px] text-slate-400">{insights.data_facts_note}</p>
      )}
    </section>
  );
}
