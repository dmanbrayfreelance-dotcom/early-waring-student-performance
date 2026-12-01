import React, { useState, useEffect, useCallback } from "react";
import Sidebar from "./components/Sidebar";
import Header from "./components/Header";
import ApiConfigModal from "./components/ApiConfigModal";
import DashboardView from "./views/DashboardView";
import RiskListView from "./views/RiskListView";
import InterventionsView from "./views/InterventionsView";
import InsightsView from "./views/InsightsView";
import BenchmarksView from "./views/BenchmarksView";
import WhatIfView from "./views/WhatIfView";
import UploadView from "./views/UploadView";
import {
  resolveApiBase,
  saveApiBase,
  getOverview,
  getStudents,
  getStudentDetail,
  getAiInsights,
  getBenchmarks,
} from "./api/client";

export default function App() {
  const [apiBase, setApiBase] = useState(() => resolveApiBase());
  const [activeView, setActiveView] = useState("dashboard");
  const [mode, setMode] = useState("early_warning");
  const [dataset, setDataset] = useState("mat");

  // Risk List Filters
  const [tierFilter, setTierFilter] = useState("All");
  const [searchQuery, setSearchQuery] = useState("");

  // API Data State
  const [overview, setOverview] = useState(null);
  const [overviewLoading, setOverviewLoading] = useState(true);
  const [overviewError, setOverviewError] = useState("");

  const [students, setStudents] = useState([]);
  const [studentsLoading, setStudentsLoading] = useState(true);

  const [insights, setInsights] = useState(null);
  const [benchmarks, setBenchmarks] = useState({});

  const [selectedStudentDetail, setSelectedStudentDetail] = useState(null);
  const [isApiModalOpen, setIsApiModalOpen] = useState(false);

  const fetchOverview = useCallback(async () => {
    setOverviewLoading(true);
    setOverviewError("");
    try {
      const data = await getOverview(apiBase, mode, dataset);
      setOverview(data);
    } catch (err) {
      setOverviewError(err.message);
    } finally {
      setOverviewLoading(false);
    }
  }, [apiBase, mode, dataset]);

  const fetchStudents = useCallback(async () => {
    setStudentsLoading(true);
    try {
      const data = await getStudents(apiBase, mode, dataset, tierFilter, searchQuery);
      setStudents(Array.isArray(data) ? data : []);
    } catch (err) {
      console.error("Failed to load students:", err);
    } finally {
      setStudentsLoading(false);
    }
  }, [apiBase, mode, dataset, tierFilter, searchQuery]);

  const fetchInsights = useCallback(async () => {
    try {
      const data = await getAiInsights(apiBase, mode, dataset);
      setInsights(data);
    } catch (err) {
      console.error("Failed to load AI insights:", err);
    }
  }, [apiBase, mode, dataset]);

  const fetchBenchmarks = useCallback(async () => {
    try {
      const data = await getBenchmarks(apiBase, mode, dataset);
      setBenchmarks(data || {});
    } catch (err) {
      console.error("Failed to load benchmarks:", err);
    }
  }, [apiBase, mode, dataset]);

  useEffect(() => {
    fetchOverview();
    fetchInsights();
    fetchBenchmarks();
  }, [fetchOverview, fetchInsights, fetchBenchmarks]);

  useEffect(() => {
    fetchStudents();
  }, [fetchStudents]);

  const handleSaveApiBase = (newUrl) => {
    const resolved = saveApiBase(newUrl);
    setApiBase(resolved);
  };

  const handleOpenCaseFromInterventions = async (studentId) => {
    setActiveView("risk-list");
    try {
      const detail = await getStudentDetail(apiBase, studentId, mode, dataset);
      setSelectedStudentDetail(detail);
    } catch (err) {
      console.error("Failed to open student case:", err);
    }
  };

  return (
    <div className="bg-surface text-slate-800 antialiased font-sans flex h-screen overflow-hidden">
      <Sidebar
        activeView={activeView}
        onSelectView={setActiveView}
        mode={mode}
        onChangeMode={setMode}
        dataset={dataset}
        onChangeDataset={setDataset}
      />

      <main className="flex-1 flex flex-col overflow-y-auto bg-slate-50">
        <Header
          mode={mode}
          dataset={dataset}
          apiBase={apiBase}
          onOpenApiModal={() => setIsApiModalOpen(true)}
          onSelectUpload={() => setActiveView("upload")}
        />

        <div className="p-8 max-w-7xl w-full mx-auto flex-1">
          {activeView === "dashboard" && (
            <DashboardView
              overview={overview}
              loading={overviewLoading}
              error={overviewError}
              onNavigate={setActiveView}
            />
          )}

          {activeView === "risk-list" && (
            <RiskListView
              students={students}
              loading={studentsLoading}
              tierFilter={tierFilter}
              onTierChange={setTierFilter}
              searchQuery={searchQuery}
              onSearchChange={setSearchQuery}
              apiBase={apiBase}
              mode={mode}
              dataset={dataset}
              selectedStudentDetail={selectedStudentDetail}
              onSelectStudentDetail={setSelectedStudentDetail}
              onCloseStudentDetail={() => setSelectedStudentDetail(null)}
            />
          )}

          {activeView === "interventions" && (
            <InterventionsView
              students={students}
              onOpenCase={handleOpenCaseFromInterventions}
            />
          )}

          {activeView === "insights" && <InsightsView insights={insights} />}

          {activeView === "benchmarks" && <BenchmarksView benchmarks={benchmarks} />}

          {activeView === "whatif" && (
            <WhatIfView
              students={students}
              apiBase={apiBase}
              mode={mode}
              dataset={dataset}
            />
          )}

          {activeView === "upload" && (
            <UploadView apiBase={apiBase} mode={mode} dataset={dataset} />
          )}
        </div>
      </main>

      <ApiConfigModal
        isOpen={isApiModalOpen}
        currentUrl={apiBase}
        onClose={() => setIsApiModalOpen(false)}
        onSave={handleSaveApiBase}
      />
    </div>
  );
}
