import React from "react";
import { Clock, BookOpen, Heart } from "lucide-react";

export default function InterventionsView({ students, onOpenCase }) {
  // Protocol assignment rule (same rule for the cards and the roster); counts are computed, not hardcoded.
  const protocolOf = (s) =>
    s.absences >= 10
      ? "Attendance Recovery Contract"
      : s.failures > 0
      ? "Prerequisite Remedial Foundation"
      : "Study Habits & Peer Circle";
  const flagged = students.filter(
    (s) => s.predicted_risk_tier === "High Risk" || s.predicted_risk_tier === "Medium Risk"
  );
  const counts = flagged.reduce((acc, s) => {
    const p = protocolOf(s);
    acc[p] = (acc[p] || 0) + 1;
    return acc;
  }, {});
  const activeCases = flagged.slice(0, 15);

  return (
    <section className="space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Interventions Management</h1>
        <p className="text-sm text-slate-500">
          Advising protocols assigned by rule to students predicted High or Medium risk (delivery is not tracked)
        </p>
      </div>

      {/* 3 Feature Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-2">
          <div className="w-9 h-9 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center">
            <Clock className="w-5 h-5" />
          </div>
          <h3 className="font-bold text-slate-900 text-sm">Attendance Recovery Contract</h3>
          <p className="text-xs text-slate-500">
            Targeted for students with absences &ge; 10 sessions. Includes mandatory weekly faculty sign-offs.
          </p>
          <div className="text-xs font-semibold text-blue-600 pt-1">{counts["Attendance Recovery Contract"] || 0} flagged students</div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-2">
          <div className="w-9 h-9 rounded-lg bg-purple-50 text-purple-600 flex items-center justify-center">
            <BookOpen className="w-5 h-5" />
          </div>
          <h3 className="font-bold text-slate-900 text-sm">Prerequisite Remedial Foundation</h3>
          <p className="text-xs text-slate-500">
            Supervised problem-solving workshops and question-bank reviews for past failures.
          </p>
          <div className="text-xs font-semibold text-purple-600 pt-1">{counts["Prerequisite Remedial Foundation"] || 0} flagged students</div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-2">
          <div className="w-9 h-9 rounded-lg bg-emerald-50 text-emerald-600 flex items-center justify-center">
            <Heart className="w-5 h-5" />
          </div>
          <h3 className="font-bold text-slate-900 text-sm">Campus Wellness &amp; Study Circles</h3>
          <p className="text-xs text-slate-500">
            Independent study timetables, peer mentoring circle, and lifestyle counseling.
          </p>
          <div className="text-xs font-semibold text-emerald-600 pt-1">{counts["Study Habits & Peer Circle"] || 0} flagged students</div>
        </div>
      </div>

      <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4">
        <h3 className="text-sm font-semibold text-slate-800">Flagged Students &amp; Assigned Protocols (top 15 by risk)</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 uppercase font-semibold">
              <tr>
                <th className="px-4 py-2.5">Student</th>
                <th className="px-4 py-2.5">Risk Tier</th>
                <th className="px-4 py-2.5">Priority</th>
                <th className="px-4 py-2.5">Protocol Title</th>
                <th className="px-4 py-2.5">Action Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {activeCases.length === 0 ? (
                <tr>
                  <td colSpan={5} className="text-center py-6 text-slate-400">
                    No active High/Medium risk advising cases found.
                  </td>
                </tr>
              ) : (
                activeCases.map((s) => {
                  const protocol = protocolOf(s);
                  const priority = s.predicted_risk_tier === "High Risk" ? "Urgent" : "Moderate";
                  const pBadge =
                    priority === "Urgent"
                      ? "bg-red-100 text-red-800"
                      : "bg-amber-100 text-amber-800";

                  return (
                    <tr key={s.student_id} className="hover:bg-slate-50/80 transition">
                      <td className="px-4 py-2.5 font-bold text-slate-800">{s.student_id}</td>
                      <td className="px-4 py-2.5">
                        <span
                          className={
                            s.predicted_risk_tier === "High Risk" ? "badge-high" : "badge-med"
                          }
                        >
                          {s.predicted_risk_tier}
                        </span>
                      </td>
                      <td className="px-4 py-2.5">
                        <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${pBadge}`}>
                          {priority}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-slate-700 font-medium">{protocol}</td>
                      <td className="px-4 py-2.5">
                        <button
                          onClick={() => onOpenCase(s.student_id)}
                          className="text-xs text-blue-600 font-semibold hover:underline"
                        >
                          View Student ➔
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
