import React, { useState, useMemo, useRef } from "react";
import { Search, X } from "lucide-react";
import ApexChart from "../components/ApexChart";
import { getStudentDetail } from "../api/client";

function riskBadgeClass(tier) {
  if (tier === "High Risk") return "badge-high";
  if (tier === "Medium Risk") return "badge-med";
  return "badge-low";
}

export default function RiskListView({
  students,
  loading,
  tierFilter,
  onTierChange,
  searchQuery,
  onSearchChange,
  apiBase,
  mode,
  dataset,
  selectedStudentDetail,
  onSelectStudentDetail,
  onCloseStudentDetail,
}) {
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState("");
  const modalRef = useRef(null);

  const inspectStudent = async (studentId) => {
    setDetailLoading(true);
    setDetailError("");
    try {
      const data = await getStudentDetail(apiBase, studentId, mode, dataset);
      onSelectStudentDetail(data);
      setTimeout(() => {
        modalRef.current?.scrollIntoView({ behavior: "smooth" });
      }, 60);
    } catch (err) {
      setDetailError(err.message);
    } finally {
      setDetailLoading(false);
    }
  };

  const localShapConfig = useMemo(() => {
    if (!selectedStudentDetail) return { categories: [], data: [] };
    const attr = selectedStudentDetail.local_attribution || {};
    const drivers = (attr.risk_drivers || []).slice(0, 4);
    const protect = (attr.protective_factors || []).slice(0, 4);
    const combined = [...drivers, ...protect];
    return {
      categories: combined.map((d) => String(d.feature || "").substring(0, 16)),
      data: combined.map((d) => parseFloat((d.attribution || 0).toFixed(3))),
    };
  }, [selectedStudentDetail]);

  const localShapOptions = useMemo(
    () => ({
      chart: { toolbar: { show: false } },
      plotOptions: {
        bar: {
          horizontal: true,
          borderRadius: 4,
          colors: {
            ranges: [
              { from: -100, to: 0, color: "#10b981" },
              { from: 0.001, to: 100, color: "#ef4444" },
            ],
          },
        },
      },
      xaxis: {
        categories: localShapConfig.categories,
        labels: { style: { colors: "#64748b", fontSize: "10px" } },
      },
      yaxis: {
        labels: { style: { colors: "#334155", fontSize: "11px", fontWeight: 500 } },
      },
      grid: { borderColor: "#f1f5f9" },
      dataLabels: { enabled: false },
    }),
    [localShapConfig]
  );

  const localShapSeries = useMemo(
    () => [{ name: "SHAP Impact", data: localShapConfig.data }],
    [localShapConfig]
  );

  const tiers = ["All", "High Risk", "Medium Risk", "Low Risk"];
  const profile = selectedStudentDetail?.profile;

  return (
    <section className="space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Student Risk List</h1>
        <p className="text-sm text-slate-500">
          Ranked early-warning watchlist with individual diagnostic inspector
        </p>
      </div>

      {/* Filter Controls */}
      <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4 shadow-sm">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="text-xs font-semibold text-slate-600">Risk Tier:</span>
          {tiers.map((tier) => (
            <button
              key={tier}
              onClick={() => onTierChange(tier)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
                tierFilter === tier
                  ? "bg-blue-600 text-white"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              {tier}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-3">
          <div className="relative">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => onSearchChange(e.target.value)}
              placeholder="Search student ID..."
              className="pl-9 pr-4 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded-lg outline-none focus:border-blue-500 w-52"
            />
          </div>
        </div>
      </div>

      {/* Student Table */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden shadow-sm">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50/80 border-b border-slate-200 text-slate-500 uppercase font-semibold">
              <tr>
                <th className="px-5 py-3">Student ID</th>
                <th className="px-4 py-3">Predicted Risk</th>
                <th className="px-4 py-3">P(High Risk)</th>
                <th className="px-4 py-3">Predicted Grade (G3)</th>
                <th className="px-4 py-3">Pass/Fail (P(Fail))</th>
                <th className="px-4 py-3">Early Grade (G1)</th>
                <th className="px-4 py-3">Study Time</th>
                <th className="px-4 py-3">Failures</th>
                <th className="px-4 py-3">Absences</th>
                <th className="px-4 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-medium">
              {loading ? (
                <tr>
                  <td colSpan={10} className="text-center py-8 text-slate-400">
                    Loading student risk watchlist...
                  </td>
                </tr>
              ) : students.length === 0 ? (
                <tr>
                  <td colSpan={10} className="text-center py-8 text-slate-400">
                    No students match the active filter criteria.
                  </td>
                </tr>
              ) : (
                students.map((s) => (
                  <tr
                    key={s.student_id}
                    onClick={() => inspectStudent(s.student_id)}
                    className="hover:bg-slate-50/80 transition cursor-pointer"
                  >
                    <td className="px-5 py-3 font-bold text-slate-900">{s.student_id}</td>
                    <td className="px-4 py-3">
                      <span className={riskBadgeClass(s.predicted_risk_tier)}>
                        {s.predicted_risk_tier}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-slate-700 font-semibold">
                      {s.risk_score || 0}%
                    </td>
                    <td className="px-4 py-3 font-bold text-slate-900">
                      {(s.predicted_final_score || 0).toFixed(1)} / 20
                    </td>
                    <td className="px-4 py-3">
                      <span className={s.predicted_pass_fail === "Fail" ? "text-red-600 font-bold" : "text-emerald-600 font-bold"}>
                        {s.predicted_pass_fail ?? "--"}
                      </span>
                      <span className="text-slate-400 ml-1">
                        ({s.prob_fail !== undefined && s.prob_fail !== null ? Number(s.prob_fail).toFixed(2) : "--"})
                      </span>
                    </td>
                    <td className="px-4 py-3 text-slate-600">{s.G1 ?? "--"} / 20</td>
                    <td className="px-4 py-3 text-slate-600">{s.studytime ?? "--"}</td>
                    <td className="px-4 py-3 text-slate-600">
                      {s.failures !== undefined ? s.failures : "--"}
                    </td>
                    <td className="px-4 py-3 text-slate-600">
                      {s.absences !== undefined ? s.absences : "--"}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <button className="px-2.5 py-1 text-xs font-semibold text-blue-600 bg-blue-50 hover:bg-blue-100 rounded-md transition">
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {detailError && (
        <div className="bg-red-50 border border-red-200 rounded-xl p-4 text-xs text-red-700 font-semibold">
          Failed to inspect student: {detailError}
        </div>
      )}

      {detailLoading && (
        <div className="bg-white border border-slate-200 rounded-xl p-6 text-center text-xs text-slate-500">
          Calculating local SHAP feature attributions...
        </div>
      )}

      {/* Student Deep Dive Modal / Drawer */}
      {selectedStudentDetail && profile && (
        <div
          ref={modalRef}
          className="bg-white border border-slate-200 rounded-xl p-6 shadow-md space-y-6 animate-fade-in"
        >
          <div className="flex items-center justify-between pb-3 border-b border-slate-200">
            <div>
              <h2 className="text-lg font-bold text-slate-900">
                Student Diagnostic Inspector: {profile.student_id}
              </h2>
              <p className="text-xs text-slate-500">
                School: {profile.school || "GP"} • Sex: {profile.sex || "F"} • Age:{" "}
                {profile.age || 17}
              </p>
            </div>
            <button
              onClick={onCloseStudentDetail}
              className="text-slate-400 hover:text-slate-600"
            >
              <X className="w-5 h-5" />
            </button>
          </div>

          {/* Quick Metrics */}
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <div className="text-[11px] text-slate-500 font-medium">Risk Status</div>
              <div className="mt-1">
                <span className={riskBadgeClass(profile.predicted_risk_tier)}>
                  {profile.predicted_risk_tier}
                </span>
              </div>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <div className="text-[11px] text-slate-500 font-medium">Predicted Final Grade</div>
              <div className="text-base font-bold text-slate-900 mt-1">
                {(profile.predicted_final_score || 0).toFixed(1)} / 20
              </div>
              <div className="text-[11px] text-slate-500 mt-1">
                Pass/Fail classifier:{" "}
                <span className={profile.predicted_pass_fail === "Fail" ? "text-red-600 font-bold" : "text-emerald-600 font-bold"}>
                  {profile.predicted_pass_fail ?? "--"}
                </span>{" "}
                (P(Fail) = {profile.prob_fail !== undefined && profile.prob_fail !== null ? Number(profile.prob_fail).toFixed(3) : "--"})
              </div>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <div className="text-[11px] text-slate-500 font-medium">Early Grade (G1)</div>
              <div className="text-base font-bold text-slate-900 mt-1">
                {profile.G1 || "--"} / 20
              </div>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <div className="text-[11px] text-slate-500 font-medium">Prior Failures</div>
              <div className="text-base font-bold text-slate-900 mt-1">
                {profile.failures || 0}
              </div>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <div className="text-[11px] text-slate-500 font-medium">Absences</div>
              <div className="text-base font-bold text-slate-900 mt-1">
                {profile.absences || 0} sessions
              </div>
            </div>
          </div>

          {/* Local SHAP + Recommendations */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 pt-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-800 mb-1">
                Local SHAP Attributions (Drivers vs Protective)
              </h3>
              <p className="text-[11px] text-slate-400 mb-3">
                {selectedStudentDetail?.local_attribution?.status === "available"
                  ? `${selectedStudentDetail.local_attribution.method} · ${selectedStudentDetail.local_attribution.model_name} · P(${selectedStudentDetail.local_attribution.target_class}) = ${Number(selectedStudentDetail.local_attribution.target_probability).toFixed(3)} · units: ${selectedStudentDetail.local_attribution.output_space_label}`
                  : ""}
              </p>
              <div className="h-64">
                {localShapConfig.categories.length > 0 ? (
                  <ApexChart
                    options={localShapOptions}
                    series={localShapSeries}
                    type="bar"
                    height={240}
                  />
                ) : (
                  <div className="h-full flex items-center justify-center text-xs text-slate-400">
                    {selectedStudentDetail?.local_attribution?.reason
                      ? `SHAP explanation unavailable: ${selectedStudentDetail.local_attribution.reason}`
                      : "No local attributions available."}
                  </div>
                )}
              </div>
            </div>

            <div>
              <h3 className="text-sm font-semibold text-slate-800 mb-3">
                Prescriptive Faculty Advising Protocol
              </h3>
              <div className="space-y-3 overflow-y-auto max-h-72 pr-1">
                {(selectedStudentDetail.recommendations || []).map((r, idx) => {
                  const badgeCol =
                    r.priority === "Urgent"
                      ? "bg-red-100 text-red-800"
                      : r.priority === "High"
                      ? "bg-amber-100 text-amber-800"
                      : "bg-blue-100 text-blue-800";
                  return (
                    <div
                      key={idx}
                      className="bg-slate-50 border border-slate-200 rounded-lg p-3 space-y-1.5 text-xs"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-bold text-slate-800">{r.title}</span>
                        <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${badgeCol}`}>
                          {r.priority}
                        </span>
                      </div>
                      <p className="text-slate-600 font-medium">{r.finding}</p>
                      <ul className="list-disc pl-4 space-y-0.5 text-slate-500 text-[11px]">
                        {(r.action_items || []).map((act, i) => (
                          <li key={i}>{act}</li>
                        ))}
                      </ul>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
