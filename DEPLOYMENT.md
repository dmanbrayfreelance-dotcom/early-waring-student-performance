# 🚀 Deployment & Local Execution Guide

This guide covers running **StudentSignals** locally (verified) and configuring cloud deployment for:
- **Backend (Python Flask REST API + 7-Family Models + SHAP)** on **[Render](https://render.com/)**
- **Frontend (React + Vite + Tailwind CSS + ApexCharts SPA)** on **[Vercel](https://vercel.com/)** or served directly by Flask from `frontend/dist/`
- **Streamlit Faculty Dashboard** (`app.py`) on port `8501`

---

## 💻 Verified Local Execution (Recommended for Demonstration)

Use the pinned Python 3.10 environment (`requirements-lock.txt`) so `numpy==2.2.6`, `scikit-learn==1.7.2`, boosting libraries, `torch==2.14.1+cpu`, `pytorch-tabnet==4.1.0`, and `shap==0.49.1` match the saved artifacts.

```powershell
# 1. Unified Flask API + built React SPA (http://localhost:8000)
.venv\Scripts\python.exe -m backend.app

# 2. Interactive Streamlit Dashboard (http://localhost:8501)
.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8501
```

If you modify files in `frontend/src/`, rebuild the production bundle served by Flask:

```powershell
npm run build
```

When running on `localhost:8000`, the React client automatically calls same-origin `/api/*` endpoints without configuration.

---

## 🏛️ Cloud Deployment Configuration (Unverified Post-Phase 3)

> **⚠️ Status Notice:** `backend/requirements.txt` and `render.yaml` have been updated to pin the Phase 3–6 runtime dependencies (`numpy==2.2.6`, `scikit-learn==1.7.2`, `xgboost`, `lightgbm`, `catboost`, `torch==2.14.1+cpu`, `pytorch-tabnet`, `shap`). **Live cloud deployment on Render/Vercel has not been re-tested after this upgrade** and is not claimed as verified.

### Important Memory & Artifact Considerations for Render
1. **Working-set memory**: Loading all 4 configurations (`early_warning`/`full_feature` × `mat`/`por`, 12 models + 12 SHAP caches + PyTorch runtime) reaches **~378 MB RSS** locally. Render's free tier provides **512 MB RAM**; Uvicorn starts with one process and the ASGI adapter uses four WSGI worker threads to stay within a single process, though simultaneous traffic across all 4 configurations may approach the 512 MB limit.
2. **Artifact availability**: `artifacts/` (~132 MB active models/SHAP/metrics, excluding `_archive_pre_phase3_2026-11-24/`) must be present in the deployed repository or mounted storage for Flask to serve predictions.

### Part 1: Render Backend Configuration (`render.yaml`)
- **Build Command:** `pip install -r backend/requirements.txt`
- **Start Command:** `uvicorn backend.asgi:app --host 0.0.0.0 --port $PORT --workers 1`
- **Python Version:** `3.10.16` (pinned in `render.yaml` for serialization compatibility)

### Part 2: Vercel Frontend Configuration (`vercel.json`)
- **Install Command:** `cd frontend && npm install`
- **Build Command:** `cd frontend && npm run build`
- **Output Directory:** `frontend/dist`
- Once deployed, use the **API Config** button in the React header to point the SPA to your Render backend URL (saved in `localStorage`).
