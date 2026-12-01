import React, { useMemo } from "react";
import {
  Users,
  AlertTriangle,
  Clock,
  TrendingDown,
  ShieldAlert,
  ClipboardCheck,
  ArrowRight,
} from "lucide-react";
import ApexChart from "../components/ApexChart";

export default function DashboardView({ overview, loading, error, onNavigate }) {
  const kpis = overview?.kpis || {};
  const summary = overview?.intervention_summary || {};
  const byType = overview?.by_type || [];
  const byTier = overview?.by_tier || [];

  const byTypeOptions = useMemo(
    () => ({
      chart: { toolbar: { show: false } },
      plotOptions: {
        bar: {
          horizontal: true,
          borderRadius: 4,
          barHeight: "55%",
        },
      },
      colors: ["#0284c7"],
      dataLabels: { enabled: false },
      xaxis: {
        categories: byType.map((d) => d.type),
        labels: { style: { colors: "#64748b", fontSize: "11px" } },
        axisBorder: { show: false },
      },
      yaxis: {
        labels: { style: { colors: "#334155", fontSize: "11px", fontWeight: 500 } },
      },
      grid: { borderColor: "#f1f5f9", strokeDashArray: 3 },
    }),
    [byType]
  );

  const byTypeSeries = useMemo(
    () => [{ name: "Recommended", data: byType.map((d) => d.count) }],
    [byType]
  );

  const byTierOptions = useMemo(
    () => ({
      labels: byTier.map((d) => d.tier),
      colors: byTier.map((d) => d.color),
      legend: {
        position: "bottom",
        fontSize: "11px",
        fontWeight: 500,
        labels: { colors: "#64748b" },
      },
      plotOptions: {
        pie: {
          donut: {
            size: "65%",
            labels: {
              show: true,
              total: {
                show: true,
                label: "Total Students",
                color: "#64748b",
                fontSize: "11px",
              },
            },
          },
        },
      },
      dataLabels: { enabled: false },
    }),
    [byTier]
  );

  const byTierSeries = useMemo(() => byTier.map((d) => d.count), [byTier]);

  const kpiCards = [
    {
      label: "Total Students",
      value: loading ? "..." : kpis.total_students ?? "--",
      icon: Users,
      boxClass: "bg-blue-50 text-blue-600",
    },
    {
      label: "High Risk",
      value: loading ? "..." : kpis.high_risk ?? "--",
      icon: AlertTriangle,
      boxClass: "bg-red-50 text-red-500",
    },
    {
      label: "Attendance Warnings",
      value: loading ? "..." : kpis.attendance_warnings ?? "--",
      icon: Clock,
      boxClass: "bg-amber-50 text-amber-500",
    },
    {
      label: "Grade Warnings",
      value: loading ? "..." : kpis.grade_warnings ?? "--",
      icon: TrendingDown,
      boxClass: "bg-orange-50 text-orange-500",
    },
    {
      label: "Prior Failures (1+)",
      value: loading ? "..." : kpis.discipline_incidents ?? "--",
      icon: ShieldAlert,
      boxClass: "bg-indigo-50 text-indigo-500",
    },
  ];

  const statPills = [
    // Computed by the backend from the recommendation engine; no hardcoded fallbacks.
    { label: "Recommended Interventions", value: summary.recommended_total ?? "--" },
    { label: "Urgent", value: summary.urgent ?? "--" },
    { label: "Students With Recommendations", value: summary.students_with_recommendations ?? "--" },
    { label: "Students Flagged (High + Medium)", value: summary.students_flagged ?? "--" },
  ];

  return (
    <section className="space-y-6 animate-fade-in">
      {error && (
        <div className="bg-red-50 border border-red-200 rounded-xl p-4 text-xs font-semibold text-red-700">
          Failed to fetch cohort overview: {error}
        </div>
      )}

      {/* Top Notification Banner */}
      <div className="bg-blue-50/70 border border-blue-200 rounded-xl p-4 flex flex-wrap items-center justify-between gap-3 text-sm text-blue-900 shadow-sm">
        <span>
          Showing predictions of the deployed models for {overview?.population || "the held-out test students"} of the UCI Student Performance dataset. Upload your own CSV to score new students.
        </span>
        <button
          onClick={() => onNavigate("upload")}
          className="px-4 py-2 bg-blue-900 hover:bg-blue-950 text-white rounded-lg text-xs font-semibold transition"
        >
          Upload Your Data
        </button>
      </div>

      {/* Section Title & Action */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Dashboard</h1>
          <p className="text-sm text-slate-500">Student risk overview &amp; early-warning telemetrics</p>
        </div>
        <button
          onClick={() => onNavigate("risk-list")}
          className="inline-flex items-center gap-1.5 text-sm font-semibold text-slate-700 hover:text-blue-600 transition"
        >
          <span>View All Students</span>
          <ArrowRight className="w-4 h-4" />
        </button>
      </div>

      {/* 5 KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        {kpiCards.map((card) => {
          const Icon = card.icon;
          return (
            <div
              key={card.label}
              className="bg-white border border-slate-200 rounded-xl p-4 flex items-center gap-3.5 shadow-sm"
            >
              <div className={`w-11 h-11 rounded-lg flex items-center justify-center ${card.boxClass}`}>
                <Icon className="w-5 h-5" />
              </div>
              <div>
                <div className="text-xs font-medium text-slate-500">{card.label}</div>
                <div className="text-2xl font-bold text-slate-900">{card.value}</div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Intervention Overview Card */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-6">
        <div className="flex items-center gap-2 text-slate-900 font-semibold text-base">
          <ClipboardCheck className="w-5 h-5 text-blue-600" />
          <span>Recommended Interventions</span>
          <span className="text-xs font-normal text-slate-400">
            (generated by the recommendation engine for this watch-list; delivery is not tracked)
          </span>
        </div>

        {/* 4 Stat Pills */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {statPills.map((pill) => (
            <div
              key={pill.label}
              className="bg-slate-50/80 border border-slate-100 rounded-lg p-4 text-center"
            >
              <div className="text-2xl font-bold text-slate-900">{pill.value}</div>
              <div className="text-xs font-medium text-slate-500 mt-1">{pill.label}</div>
            </div>
          ))}
        </div>

        {/* Two Side-by-Side Charts */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 pt-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-700 mb-3">By Category</h3>
            <div className="h-64">
              {byType.length > 0 && (
                <ApexChart options={byTypeOptions} series={byTypeSeries} type="bar" height={240} />
              )}
            </div>
          </div>
          <div>
            <h3 className="text-sm font-semibold text-slate-700 mb-3">Students By Predicted Risk Tier</h3>
            <div className="h-64 flex items-center justify-center">
              {byTier.length > 0 && (
                <ApexChart options={byTierOptions} series={byTierSeries} type="donut" height={240} />
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
