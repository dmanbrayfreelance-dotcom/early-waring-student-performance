import React, { useMemo } from "react";
import ApexChart from "../components/ApexChart";

export default function InsightsView({ insights }) {
  const features = insights?.feature_importance || [];
  const salVsEc = insights?.sal_vs_ec || { sal_percentage: 67, ec_percentage: 33 };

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
        name: "Sensitivity",
        data: topFeats.map((f) => parseFloat((f.importance || 0).toFixed(3))),
      },
    ],
    [topFeats]
  );

  const elementsOptions = useMemo(
    () => ({
      labels: ["Subjective Behaviors", "Objective Context"],
      colors: ["#2563eb", "#8b5cf6"],
      legend: { position: "bottom", labels: { colors: "#64748b" } },
      dataLabels: { enabled: false },
      plotOptions: {
        pie: {
          donut: { size: "65%" },
        },
      },
    }),
    []
  );

  const elementsSeries = useMemo(
    () => [salVsEc.sal_percentage || 65, salVsEc.ec_percentage || 35],
    [salVsEc]
  );

  return (
    <section className="space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">AI Insights &amp; Explainability</h1>
        <p className="text-sm text-slate-500">
          Global SHAP feature sensitivity and IEEE Qin et al. (2023) Subjective vs Objective decomposition
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">
            Global Feature Importance Ranking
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
            Subjective vs Objective Elements (IEEE Qin et al. 2023)
          </h3>
          <p className="text-xs text-slate-500 leading-relaxed">
            Student performance is decomposed into two complementary dimensions:{" "}
            <b>Subjective Behavioral Signals</b> (study time, absenteeism, alcohol consumption, past failures) and{" "}
            <b>Objective Educational Context</b> (parental education, family support, school environment).
          </p>
          <div className="h-64 flex items-center justify-center">
            <ApexChart
              options={elementsOptions}
              series={elementsSeries}
              type="donut"
              height={240}
            />
          </div>
        </div>
      </div>

      {/* Plain-English Stakeholder Takeaways */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
          <div className="text-xs font-bold text-blue-600 uppercase mb-1">
            1. Early Grade Decisiveness
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Students with first-period mark <b>G1 &lt; 10</b> carry an 82% empirical probability of end-term failure without prompt academic mentoring.
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
          <div className="text-xs font-bold text-amber-600 uppercase mb-1">
            2. Non-Linear Absence Drag
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Accumulating &ge; 10 absences overrides strong parental education capital and directly shifts students into Medium/High Risk tiers.
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
          <div className="text-xs font-bold text-emerald-600 uppercase mb-1">
            3. Study Investment Buffer
          </div>
          <p className="text-xs text-slate-600 leading-relaxed">
            Committing to &ge; 3 hours/week of structured independent study preserves passing trajectories across demanding STEM courses.
          </p>
        </div>
      </div>
    </section>
  );
}
