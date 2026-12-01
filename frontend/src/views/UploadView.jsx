import React, { useState, useRef } from "react";
import { UploadCloud } from "lucide-react";
import { uploadStudentCsv } from "../api/client";

function riskBadgeClass(tier) {
  if (tier === "High Risk") return "badge-high";
  if (tier === "Medium Risk") return "badge-med";
  return "badge-low";
}

export default function UploadView({ apiBase, mode, dataset }) {
  const [uploading, setUploading] = useState(false);
  const [statusMessage, setStatusMessage] = useState(null);
  const [uploadResult, setUploadResult] = useState(null);
  const fileInputRef = useRef(null);
  const resultBoxRef = useRef(null);

  const handleFile = async (file) => {
    if (!file) return;
    setUploading(true);
    setStatusMessage({
      type: "info",
      text: `⏳ Uploading and scoring '${file.name}'...`,
    });

    try {
      const result = await uploadStudentCsv(apiBase, mode, dataset, file);
      setStatusMessage({
        type: "success",
        text: `✅ Successfully scored ${result.total_records} student records!`,
      });
      setUploadResult(result);
      setTimeout(() => {
        resultBoxRef.current?.scrollIntoView({ behavior: "smooth" });
      }, 60);
    } catch (err) {
      setStatusMessage({
        type: "error",
        text: `❌ Error: ${err.message}`,
      });
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  return (
    <section className="space-y-6 animate-fade-in">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Upload Student Data</h1>
        <p className="text-sm text-slate-500">
          Upload custom CSV files to generate instant batch predictions and risk scores
        </p>
      </div>

      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          const f = e.dataTransfer.files?.[0];
          if (f) handleFile(f);
        }}
        className="bg-white border border-slate-200 rounded-xl p-8 shadow-sm text-center space-y-4"
      >
        <div className="w-14 h-14 rounded-full bg-blue-50 text-blue-600 flex items-center justify-center mx-auto">
          <UploadCloud className="w-7 h-7" />
        </div>
        <div>
          <h3 className="text-sm font-bold text-slate-800">Drag &amp; drop your CSV file here</h3>
          <p className="text-xs text-slate-500 mt-1">
            Supports UCI student-mat.csv format (33 columns) or standard student records
          </p>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".csv"
          className="hidden"
          onChange={(e) => handleFile(e.target.files?.[0])}
        />

        <button
          disabled={uploading}
          onClick={() => fileInputRef.current?.click()}
          className="px-5 py-2.5 bg-blue-600 hover:bg-blue-700 disabled:opacity-60 text-white rounded-lg text-xs font-bold transition shadow-sm"
        >
          Browse File
        </button>

        {statusMessage && (
          <div
            className={`text-xs font-semibold pt-2 ${
              statusMessage.type === "error"
                ? "text-red-600"
                : statusMessage.type === "success"
                ? "text-emerald-600"
                : "text-blue-600"
            }`}
          >
            {statusMessage.text}
          </div>
        )}
      </div>

      {uploadResult && (
        <div
          ref={resultBoxRef}
          className="bg-white border border-slate-200 rounded-xl p-6 shadow-sm space-y-4 animate-fade-in"
        >
          <div className="flex items-center justify-between flex-wrap gap-2">
            <h3 className="text-sm font-bold text-slate-800">
              Scored Cohort Records ({uploadResult.total_records} students from &apos;
              {uploadResult.filename}&apos;)
            </h3>
            <span className="text-xs text-emerald-600 font-semibold bg-emerald-50 px-2.5 py-1 rounded-full border border-emerald-200">
              ✓ Batch Ingestion &amp; Scoring Complete
            </span>
          </div>

          <div className="overflow-x-auto max-h-96">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 uppercase font-semibold">
                <tr>
                  <th className="px-4 py-2.5">Student ID</th>
                  <th className="px-4 py-2.5">Predicted Final Grade</th>
                  <th className="px-4 py-2.5">Pass/Fail (P(Fail))</th>
                  <th className="px-4 py-2.5">Risk Tier</th>
                  <th className="px-4 py-2.5">Study Time</th>
                  <th className="px-4 py-2.5">Absences</th>
                  <th className="px-4 py-2.5">Prior Failures</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(uploadResult.scored_records || []).map((row, idx) => (
                  <tr key={`${row.student_id}-${idx}`} className="hover:bg-slate-50 transition">
                    <td className="px-4 py-2.5 font-bold text-slate-800">{row.student_id}</td>
                    <td className="px-4 py-2.5 font-bold text-slate-900">
                      {(row.predicted_final_score || 0).toFixed(1)} / 20
                    </td>
                    <td className="px-4 py-2.5">
                      <span className={row.predicted_pass_fail === "Fail" ? "text-red-600 font-bold" : "text-emerald-600 font-bold"}>
                        {row.predicted_pass_fail ?? "--"}
                      </span>
                      <span className="text-slate-400 ml-1">
                        ({row.prob_fail !== undefined && row.prob_fail !== null ? Number(row.prob_fail).toFixed(2) : "--"})
                      </span>
                    </td>
                    <td className="px-4 py-2.5">
                      <span className={riskBadgeClass(row.predicted_risk_tier)}>
                        {row.predicted_risk_tier}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 text-slate-600">{row.studytime ?? "--"}</td>
                    <td className="px-4 py-2.5 text-slate-600">
                      {row.absences !== undefined ? row.absences : "--"}
                    </td>
                    <td className="px-4 py-2.5 text-slate-600">
                      {row.failures !== undefined ? row.failures : 0}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
