import React, { useState, useEffect, useMemo, useRef } from "react";
import { User, Edit3, Sliders, Lightbulb, PlayCircle, Play, Award, Sparkles } from "lucide-react";
import ApexChart from "../components/ApexChart";
import { runWhatIfSimulation } from "../api/client";

function riskBadgeClass(tier) {
  if (tier === "High Risk") return "badge-high";
  if (tier === "Medium Risk") return "badge-med";
  return "badge-low";
}

function studyLabel(val) {
  const map = { 1: "< 2 hrs", 2: "2–5 hrs", 3: "5–10 hrs", 4: "> 10 hrs" };
  return `${val} (${map[val] || "Moderate"})`;
}

function alcLabel(val) {
  return `${val} (${val === 1 ? "Very Low" : val === 5 ? "High" : "Moderate"})`;
}

export default function WhatIfView({ students, apiBase, mode, dataset }) {
  const [inputMode, setInputMode] = useState("select");
  const [selectedStudentId, setSelectedStudentId] = useState("");

  // Manual custom baseline profile
  const [manualG1, setManualG1] = useState(8.0);
  const [manualAbs, setManualAbs] = useState(12);
  const [manualStudy, setManualStudy] = useState(2);
  const [manualFailures, setManualFailures] = useState(1);
  const [manualSupport, setManualSupport] = useState("no");
  const [manualAlcohol, setManualAlcohol] = useState(1);

  // Proposed intervention sliders
  const [simStudy, setSimStudy] = useState(2);
  const [simAbs, setSimAbs] = useState(4);
  const [simFailures, setSimFailures] = useState(0);
  const [simSupport, setSimSupport] = useState("no");
  const [simDalc, setSimDalc] = useState(1);
  const [simWalc, setSimWalc] = useState(1);

  // Simulation result state
  const [simLoading, setSimLoading] = useState(false);
  const [simError, setSimError] = useState("");
  const [simResult, setSimResult] = useState(null);
  const [simStudentLabel, setSimStudentLabel] = useState("");
  const resultsRef = useRef(null);

  // Sync default student when students list loads
  useEffect(() => {
    if (students.length > 0 && !selectedStudentId) {
      handleSelectStudent(students[0].student_id);
    }
  }, [students]);

  const selectedStudent = useMemo(
    () => students.find((item) => item.student_id === selectedStudentId) || null,
    [students, selectedStudentId]
  );

  const handleSelectStudent = (studentId) => {
    setSelectedStudentId(studentId);
    const s = students.find((item) => item.student_id === studentId);
    if (!s) return;
    setSimStudy(Math.min(4, (s.studytime || 2) + 1));
    setSimAbs(Math.max(0, (s.absences || 4) - 2));
    setSimFailures(Math.max(0, (s.failures || 0) - 1));
    setSimDalc(Math.min(2, s.Dalc || 1));
    setSimWalc(Math.min(3, s.Walc || 1));
  };

  const handleModeSwitch = (nextMode) => {
    setInputMode(nextMode);
    if (nextMode === "manual") {
      setSimStudy(Math.min(4, manualStudy + 1));
      setSimAbs(Math.max(0, manualAbs - 4));
      setSimFailures(Math.max(0, manualFailures - 1));
      setSimSupport("yes");
      setSimDalc(Math.min(2, manualAlcohol));
      setSimWalc(Math.min(2, manualAlcohol));
    } else if (selectedStudentId) {
      handleSelectStudent(selectedStudentId);
    }
  };

  const syncManualBaselineChange = (field, value) => {
    let nextStudy = manualStudy;
    let nextAbs = manualAbs;
    let nextFailures = manualFailures;
    let nextAlc = manualAlcohol;

    if (field === "g1") setManualG1(value);
    if (field === "abs") {
      setManualAbs(value);
      nextAbs = value;
    }
    if (field === "study") {
      setManualStudy(value);
      nextStudy = value;
    }
    if (field === "failures") {
      setManualFailures(value);
      nextFailures = value;
    }
    if (field === "support") setManualSupport(value);
    if (field === "alcohol") {
      setManualAlcohol(value);
      nextAlc = value;
    }

    setSimStudy(Math.min(4, nextStudy + 1));
    setSimAbs(Math.max(0, nextAbs - 4));
    setSimFailures(Math.max(0, nextFailures - 1));
    setSimSupport("yes");
    setSimDalc(Math.min(2, nextAlc));
    setSimWalc(Math.min(2, nextAlc));
  };

  const handleRunSimulation = async () => {
    setSimLoading(true);
    setSimError("");

    const payload = {
      mode,
      dataset,
      modifications: {
        studytime: simStudy,
        absences: simAbs,
        failures: simFailures,
        schoolsup: simSupport,
        Dalc: simDalc,
        Walc: simWalc,
      },
    };

    if (inputMode === "manual") {
      payload.custom_profile = {
        student_id: "CUSTOM-STUDENT",
        G1: manualG1,
        absences: manualAbs,
        studytime: manualStudy,
        failures: manualFailures,
        schoolsup: manualSupport,
        Dalc: manualAlcohol,
        Walc: manualAlcohol,
      };
    } else {
      payload.student_id = selectedStudentId;
    }

    try {
      const result = await runWhatIfSimulation(apiBase, payload);
      setSimResult(result);
      setSimStudentLabel(
        inputMode === "manual"
          ? "Profile: Custom Manual Student"
          : `Cohort Student: ${payload.student_id}`
      );
      setTimeout(() => {
        resultsRef.current?.scrollIntoView({ behavior: "smooth" });
      }, 60);
    } catch (err) {
      setSimError(err.message);
    } finally {
      setSimLoading(false);
    }
  };

  const probChartOptions = useMemo(
    () => ({
      chart: { toolbar: { show: false } },
      plotOptions: {
        bar: { horizontal: false, columnWidth: "45%", borderRadius: 4 },
      },
      colors: ["#94a3b8", "#2563eb"],
      xaxis: {
        categories: ["Low Risk", "Medium Risk", "High Risk"],
        labels: { style: { colors: "#64748b", fontSize: "11px" } },
      },
      yaxis: {
        max: 1.0,
        labels: { style: { colors: "#64748b", fontSize: "10px" } },
      },
      grid: { borderColor: "#f1f5f9" },
      dataLabels: { enabled: false },
    }),
    []
  );

  const probChartSeries = useMemo(() => {
    if (!simResult) return [];
    return [
      { name: "Pre-Intervention", data: simResult.baseline_probabilities || [] },
      { name: "Post-Intervention", data: simResult.simulated_probabilities || [] },
    ];
  }, [simResult]);

  return (
    <section className="space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">
          Interactive &quot;What-If&quot; Intervention Simulator
        </h1>
        <p className="text-sm text-slate-500">
          Model-based what-if estimates of grade, pass/fail and risk for an adjusted student profile
        </p>
      </div>

      <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-6">
        {/* Mode Switcher */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-4">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-bold text-slate-700 uppercase tracking-wider mr-2">
              Input Mode:
            </span>
            <button
              onClick={() => handleModeSwitch("select")}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition flex items-center gap-1.5 ${
                inputMode === "select"
                  ? "bg-blue-600 text-white"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              <User className="w-3.5 h-3.5" />
              <span>Select Existing Student</span>
            </button>
            <button
              onClick={() => handleModeSwitch("manual")}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition flex items-center gap-1.5 ${
                inputMode === "manual"
                  ? "bg-blue-600 text-white"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              <Edit3 className="w-3.5 h-3.5" />
              <span>Manual Custom Entry</span>
            </button>
          </div>
          <span className="text-[11px] text-slate-400 font-medium">
            Test hypothetical academic remediation plans
          </span>
        </div>

        {/* OPTION A: Existing Student */}
        {inputMode === "select" ? (
          <div className="space-y-3">
            <div className="flex items-center gap-4 flex-wrap">
              <label className="text-xs font-semibold text-slate-700">
                Select Student to Simulate:
              </label>
              <select
                value={selectedStudentId}
                onChange={(e) => handleSelectStudent(e.target.value)}
                className="text-xs bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5 outline-none font-medium"
              >
                {students.map((s) => (
                  <option key={s.student_id} value={s.student_id}>
                    {s.student_id} ({s.predicted_risk_tier} • G1: {s.G1 ?? "--"}/20)
                  </option>
                ))}
              </select>
            </div>
            {selectedStudent && (
              <div className="text-xs text-slate-500 bg-slate-50 border border-slate-100 rounded-lg p-2.5 flex flex-wrap items-center gap-4">
                <div className="flex items-center gap-1.5">
                  <span className="font-semibold text-slate-700">ID:</span>
                  <span className="font-bold text-slate-900">{selectedStudent.student_id}</span>
                </div>
                <div className="flex items-center gap-1.5">
                  <span className="font-semibold text-slate-700">Risk Tier:</span>
                  <span className={riskBadgeClass(selectedStudent.predicted_risk_tier)}>
                    {selectedStudent.predicted_risk_tier}
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <span className="font-semibold text-slate-700">Early Mark (G1):</span>
                  <span className="font-bold text-slate-800">{selectedStudent.G1 ?? "--"}/20</span>
                </div>
                <div className="flex items-center gap-1.5">
                  <span className="font-semibold text-slate-700">Current Absences:</span>
                  <span className="font-bold text-slate-800">
                    {selectedStudent.absences || 0} sessions
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <span className="font-semibold text-slate-700">Study Time:</span>
                  <span className="font-bold text-slate-800">
                    Level {selectedStudent.studytime || 2}
                  </span>
                </div>
              </div>
            )}
          </div>
        ) : (
          /* OPTION B: Manual Custom Entry */
          <div className="space-y-4 bg-slate-50/70 border border-slate-200 rounded-xl p-5">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <h3 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center gap-2">
                <Sliders className="w-4 h-4 text-blue-600" />
                <span>Custom Student Baseline Profile</span>
              </h3>
              <span className="text-[11px] text-slate-500">
                Define current student attributes to test interventions
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              <div className="space-y-1">
                <label className="text-xs font-semibold text-slate-700 block">
                  Baseline Exam Grade (G1, 0–20):
                </label>
                <input
                  type="number"
                  min="0"
                  max="20"
                  step="0.5"
                  value={manualG1}
                  onChange={(e) => syncManualBaselineChange("g1", parseFloat(e.target.value) || 0)}
                  className="w-full text-xs bg-white border border-slate-200 rounded-lg px-3 py-1.5 outline-none focus:border-blue-500"
                />
                <p className="text-[11px] text-slate-500">
                  Standard pass mark is 10/20. Scores under 10 indicate high academic risk.
                </p>
              </div>

              <div className="space-y-1">
                <label className="text-xs font-semibold text-slate-700 block">
                  Baseline Absences (Sessions Missed):
                </label>
                <input
                  type="number"
                  min="0"
                  max="50"
                  value={manualAbs}
                  onChange={(e) => syncManualBaselineChange("abs", parseInt(e.target.value, 10) || 0)}
                  className="w-full text-xs bg-white border border-slate-200 rounded-lg px-3 py-1.5 outline-none focus:border-blue-500"
                />
                <p className="text-[11px] text-slate-500">
                  Double-digit absences (&ge; 10) trigger severe non-linear grade penalties.
                </p>
              </div>

              <div className="space-y-1">
                <label className="text-xs font-semibold text-slate-700 block">
                  Current Weekly Study Time:
                </label>
                <select
                  value={manualStudy}
                  onChange={(e) => syncManualBaselineChange("study", parseInt(e.target.value, 10))}
                  className="w-full text-xs bg-white border border-slate-200 rounded-lg px-3 py-1.5 outline-none font-medium"
                >
                  <option value={1}>Level 1: &lt; 2 hours / week (High Risk)</option>
                  <option value={2}>Level 2: 2–5 hours / week (Moderate)</option>
                  <option value={3}>Level 3: 5–10 hours / week (Recommended)</option>
                  <option value={4}>Level 4: &gt; 10 hours / week (Intensive)</option>
                </select>
                <p className="text-[11px] text-slate-500">
                  Independent study hours outside structured lecture periods.
                </p>
              </div>

              <div className="space-y-1">
                <label className="text-xs font-semibold text-slate-700 block">
                  Prior Course Failures / Backlogs:
                </label>
                <select
                  value={manualFailures}
                  onChange={(e) => syncManualBaselineChange("failures", parseInt(e.target.value, 10))}
                  className="w-full text-xs bg-white border border-slate-200 rounded-lg px-3 py-1.5 outline-none font-medium"
                >
                  <option value={0}>0 (Clean academic standing)</option>
                  <option value={1}>1 previous subject failure</option>
                  <option value={2}>2 previous subject failures</option>
                  <option value={3}>3+ previous subject failures</option>
                </select>
                <p className="text-[11px] text-slate-500">
                  Unresolved past course deficits degrade subsequent semester courses.
                </p>
              </div>

              <div className="space-y-1">
                <label className="text-xs font-semibold text-slate-700 block">
                  Current Tutoring Support:
                </label>
                <select
                  value={manualSupport}
                  onChange={(e) => syncManualBaselineChange("support", e.target.value)}
                  className="w-full text-xs bg-white border border-slate-200 rounded-lg px-3 py-1.5 outline-none font-medium"
                >
                  <option value="no">No extra tutoring</option>
                  <option value="yes">Currently enrolled in tutoring</option>
                </select>
                <p className="text-[11px] text-slate-500">
                  Institutional remedial classes and guided faculty office hours.
                </p>
              </div>

              <div className="space-y-1">
                <label className="text-xs font-semibold text-slate-700 block">
                  Workday &amp; Weekend Alcohol (Dalc/Walc):
                </label>
                <select
                  value={manualAlcohol}
                  onChange={(e) => syncManualBaselineChange("alcohol", parseInt(e.target.value, 10))}
                  className="w-full text-xs bg-white border border-slate-200 rounded-lg px-3 py-1.5 outline-none font-medium"
                >
                  <option value={1}>1 - Very Low / Negligible</option>
                  <option value={2}>2 - Low</option>
                  <option value={3}>3 - Moderate</option>
                  <option value={4}>4 - High</option>
                </select>
                <p className="text-[11px] text-slate-500">
                  Lifestyle factors impacting cognitive focus and exam retention.
                </p>
              </div>
            </div>
          </div>
        )}

        {/* Faculty Goal Advisory Box */}
        <div className="bg-blue-50/60 border border-blue-200 rounded-lg p-3.5 flex items-start gap-3">
          <Lightbulb className="w-5 h-5 text-blue-600 flex-shrink-0 mt-0.5" />
          <div className="text-xs text-blue-900 space-y-1">
            <span className="font-bold">Faculty Goal Advisory &amp; Suggestions:</span>
            <p className="text-blue-800 leading-relaxed">
              Adjust the intervention sliders below to simulate targeted remediation.{" "}
              <b>Aim for:</b> Study Time &ge; 5–10 hrs (Level 3), Absences &le; 4 sessions, and Clearing prior backlogs with Tutoring to shift high-risk students into passing trajectories.
            </p>
          </div>
        </div>

        {/* Intervention Sliders */}
        <div className="pt-1">
          <h3 className="text-xs font-bold text-slate-800 uppercase tracking-wider mb-4 flex items-center gap-2">
            <PlayCircle className="w-4 h-4 text-emerald-600" />
            <span>Proposed Intervention Plan (Adjust Sliders to Forecast Outcomes)</span>
          </h3>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="space-y-4">
              <div>
                <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                  <span>Proposed Study Time Target:</span>
                  <span>{studyLabel(simStudy)}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={4}
                  value={simStudy}
                  onChange={(e) => setSimStudy(parseInt(e.target.value, 10))}
                  className="w-full"
                />
                <p className="text-[10px] text-slate-400 mt-0.5">
                  💡 UCI coding: level 3 = 5–10 h/week. The model's predicted change appears after calculation.
                </p>
              </div>

              <div>
                <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                  <span>Proposed Absence Ceiling:</span>
                  <span>{simAbs} sessions</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={30}
                  value={simAbs}
                  onChange={(e) => setSimAbs(parseInt(e.target.value, 10))}
                  className="w-full"
                />
                <p className="text-[10px] text-slate-400 mt-0.5">
                  💡 Absences are a model input; the predicted change appears after calculation.
                </p>
              </div>
            </div>

            <div className="space-y-4">
              <div>
                <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                  <span>Prerequisite Failures Cleared:</span>
                  <span>{simFailures} cleared</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={3}
                  value={simFailures}
                  onChange={(e) => setSimFailures(parseInt(e.target.value, 10))}
                  className="w-full"
                />
                <p className="text-[10px] text-slate-400 mt-0.5">
                  💡 Prior failures are among the strongest predictors (see AI Insights).
                </p>
              </div>

              <div>
                <label className="text-xs font-semibold text-slate-700 block mb-1">
                  Enroll in Guided Tutoring Support:
                </label>
                <div className="flex items-center gap-4 mt-2">
                  <label className="text-xs flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="radio"
                      name="sim-support"
                      value="no"
                      checked={simSupport === "no"}
                      onChange={() => setSimSupport("no")}
                    />
                    <span>No Tutoring</span>
                  </label>
                  <label className="text-xs flex items-center gap-1.5 cursor-pointer font-semibold text-blue-600">
                    <input
                      type="radio"
                      name="sim-support"
                      value="yes"
                      checked={simSupport === "yes"}
                      onChange={() => setSimSupport("yes")}
                    />
                    <span>Yes (+ Faculty Tutoring)</span>
                  </label>
                </div>
                <p className="text-[10px] text-slate-400 mt-1">
                  💡 Sets the school support (schoolsup) input for the simulation.
                </p>
              </div>
            </div>

            <div className="space-y-4">
              <div>
                <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                  <span>Workday Alcohol Moderation (Dalc):</span>
                  <span>{alcLabel(simDalc)}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={5}
                  value={simDalc}
                  onChange={(e) => setSimDalc(parseInt(e.target.value, 10))}
                  className="w-full"
                />
                <p className="text-[10px] text-slate-400 mt-0.5">
                  💡 Sets the workday alcohol (Dalc, 1–5) input for the simulation.
                </p>
              </div>

              <div>
                <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1">
                  <span>Weekend Alcohol Moderation (Walc):</span>
                  <span>{alcLabel(simWalc)}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={5}
                  value={simWalc}
                  onChange={(e) => setSimWalc(parseInt(e.target.value, 10))}
                  className="w-full"
                />
                <p className="text-[10px] text-slate-400 mt-0.5">
                  💡 Sets the weekend alcohol (Walc, 1–5) input for the simulation.
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Submit Button */}
        <div className="pt-2 flex items-center gap-4 flex-wrap">
          <button
            onClick={handleRunSimulation}
            disabled={simLoading}
            className="px-6 py-2.5 bg-blue-600 hover:bg-blue-700 disabled:opacity-60 text-white rounded-lg text-xs font-bold transition shadow-sm flex items-center gap-2"
          >
            <Play className="w-4 h-4" />
            <span>Calculate Projected Trajectory &amp; Advice</span>
          </button>
          {simLoading && (
            <span className="text-xs text-slate-500">
              Computing projected outcomes via ML Ensemble...
            </span>
          )}
          {simError && <span className="text-xs text-red-600 font-semibold">{simError}</span>}
        </div>

        {/* Simulation Results */}
        {simResult && (
          <div ref={resultsRef} className="border-t border-slate-100 pt-6 space-y-6 animate-fade-in">
            <div className="flex items-center justify-between flex-wrap gap-2">
              <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
                <Award className="w-4 h-4 text-blue-600" />
                <span>Simulated Trajectory Outcomes</span>
              </h3>
              <span className="text-xs font-semibold text-slate-500">{simStudentLabel}</span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500 font-medium">Predicted Final Grade (G3)</div>
                <div className="text-2xl font-bold text-slate-900 mt-1">
                  {(simResult.simulated_score || 0).toFixed(1)} / 20
                </div>
                <div className="text-xs font-semibold text-emerald-600 mt-1">
                  {simResult.score_delta >= 0 ? "+" : ""}
                  {(simResult.score_delta || 0).toFixed(2)} pts compared to baseline (
                  {(simResult.baseline_score || 0).toFixed(1)})
                </div>
              </div>

              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500 font-medium">Risk Tier Shift</div>
                <div className="text-lg font-bold text-slate-900 mt-2">
                  <span className="text-slate-600">{simResult.baseline_risk}</span> ➔{" "}
                  <span className={simResult.risk_reduced ? "text-emerald-600 font-extrabold" : "text-red-600 font-extrabold"}>{simResult.simulated_risk}</span>
                </div>
                {simResult.baseline_pass_fail && (
                  <div className="text-xs text-slate-600 mt-2">
                    Pass/Fail classifier: {simResult.baseline_pass_fail} (P(Fail) ={" "}
                    {Number(simResult.baseline_prob_fail).toFixed(3)}) ➔{" "}
                    <b>{simResult.simulated_pass_fail}</b> (P(Fail) ={" "}
                    {Number(simResult.simulated_prob_fail).toFixed(3)})
                  </div>
                )}
              </div>

              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4 flex items-center">
                {simResult.risk_reduced ? (
                  <div className="text-xs text-emerald-800 bg-emerald-50 border border-emerald-200 rounded p-3 w-full">
                    <b>✅ Lower predicted risk:</b> the deployed models predict a better outcome for the simulated profile (a model estimate, not a guaranteed effect).
                  </div>
                ) : (
                  <div className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded p-3 w-full">
                    <b>⚠️ No predicted improvement:</b> the simulated changes do not lower the predicted risk; consider a more intensive support plan.
                  </div>
                )}
              </div>
            </div>

            <div className="bg-slate-50/70 border border-slate-200 rounded-xl p-4">
              <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider mb-2">
                Multi-Tier Academic Risk Probability Shift
              </h4>
              <div className="h-60">
                <ApexChart
                  options={probChartOptions}
                  series={probChartSeries}
                  type="bar"
                  height={220}
                />
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-3">
              <div className="flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-purple-600" />
                <h4 className="text-sm font-bold text-slate-900">
                  Personalized Faculty Advising Suggestions
                </h4>
              </div>
              <p className="text-xs text-slate-500">
                Actionable advising protocols tailored specifically to this student&apos;s projected outcomes:
              </p>

              <div className="space-y-2.5 pt-1">
                {(simResult.suggestions || []).map((sug, idx) => {
                  const bColor =
                    sug.type === "positive" || sug.type === "success"
                      ? "bg-emerald-50 border-emerald-200 text-emerald-900"
                      : sug.type === "warning"
                      ? "bg-amber-50 border-amber-200 text-amber-900"
                      : sug.type === "critical"
                      ? "bg-red-50 border-red-200 text-red-900"
                      : "bg-blue-50 border-blue-200 text-blue-900";

                  const tagColor =
                    sug.type === "positive" || sug.type === "success"
                      ? "bg-emerald-100 text-emerald-800"
                      : sug.type === "warning"
                      ? "bg-amber-100 text-amber-800"
                      : sug.type === "critical"
                      ? "bg-red-100 text-red-800"
                      : "bg-blue-100 text-blue-800";

                  return (
                    <div key={idx} className={`border rounded-lg p-3 text-xs space-y-1 ${bColor}`}>
                      <div className="flex items-center justify-between">
                        <span className="font-bold">{sug.title}</span>
                        <span className={`text-[10px] uppercase font-bold px-2 py-0.5 rounded ${tagColor}`}>
                          {sug.category}
                        </span>
                      </div>
                      <p className="leading-relaxed opacity-95">{sug.text}</p>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
