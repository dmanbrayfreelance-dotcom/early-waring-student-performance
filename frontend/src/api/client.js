export const DEFAULT_RENDER_API = "https://early-waring-student-performance.onrender.com";

export function isLocalHostEnv() {
  const host = window.location.hostname;
  return host === "localhost" || host === "127.0.0.1" || window.location.protocol === "file:";
}

export function resolveApiBase() {
  const stored = localStorage.getItem("STUDENTSIGNALS_API_BASE");
  if (stored) return stored;
  if (window.__API_URL__) return window.__API_URL__;
  return isLocalHostEnv() ? "" : DEFAULT_RENDER_API;
}

export function saveApiBase(url) {
  const cleanUrl = (url || "").trim().replace(/\/$/, "");
  if (cleanUrl) {
    localStorage.setItem("STUDENTSIGNALS_API_BASE", cleanUrl);
    return cleanUrl;
  }
  localStorage.removeItem("STUDENTSIGNALS_API_BASE");
  return isLocalHostEnv() ? "" : DEFAULT_RENDER_API;
}

async function fetchJson(apiBase, path, options = {}) {
  const res = await fetch(`${apiBase}${path}`, options);
  if (!res.ok) {
    let errMsg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      errMsg = data.error || data.detail || errMsg;
    } catch {
      const txt = await res.text();
      if (txt) errMsg = txt;
    }
    throw new Error(errMsg);
  }
  return res.json();
}

export function getOverview(apiBase, mode, dataset) {
  return fetchJson(
    apiBase,
    `/api/overview?mode=${encodeURIComponent(mode)}&dataset=${encodeURIComponent(dataset)}`
  );
}

export function getStudents(apiBase, mode, dataset, tier = "All", search = "") {
  let url = `/api/students?mode=${encodeURIComponent(mode)}&dataset=${encodeURIComponent(dataset)}`;
  if (tier && tier !== "All") url += `&tier=${encodeURIComponent(tier)}`;
  if (search) url += `&search=${encodeURIComponent(search)}`;
  return fetchJson(apiBase, url);
}

export function getStudentDetail(apiBase, studentId, mode, dataset) {
  return fetchJson(
    apiBase,
    `/api/student/${encodeURIComponent(studentId)}?mode=${encodeURIComponent(mode)}&dataset=${encodeURIComponent(dataset)}`
  );
}

export function getAiInsights(apiBase, mode, dataset) {
  return fetchJson(
    apiBase,
    `/api/ai-insights?mode=${encodeURIComponent(mode)}&dataset=${encodeURIComponent(dataset)}`
  );
}

export function getBenchmarks(apiBase, mode, dataset) {
  return fetchJson(
    apiBase,
    `/api/benchmarks?mode=${encodeURIComponent(mode)}&dataset=${encodeURIComponent(dataset)}`
  );
}

export function runWhatIfSimulation(apiBase, payload) {
  return fetchJson(apiBase, "/api/what-if", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function uploadStudentCsv(apiBase, mode, dataset, file) {
  const formData = new FormData();
  formData.append("file", file);
  return fetchJson(
    apiBase,
    `/api/upload?mode=${encodeURIComponent(mode)}&dataset=${encodeURIComponent(dataset)}`,
    {
      method: "POST",
      body: formData,
    }
  );
}
