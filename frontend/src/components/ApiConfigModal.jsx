import React, { useState, useEffect } from "react";
import { X, Server } from "lucide-react";
import { DEFAULT_RENDER_API } from "../api/client";

export default function ApiConfigModal({ isOpen, currentUrl, onClose, onSave }) {
  const [urlInput, setUrlInput] = useState(currentUrl || DEFAULT_RENDER_API);

  useEffect(() => {
    if (isOpen) {
      setUrlInput(localStorage.getItem("STUDENTSIGNALS_API_BASE") || DEFAULT_RENDER_API);
    }
  }, [isOpen, currentUrl]);

  if (!isOpen) return null;

  const handleSubmit = (e) => {
    e.preventDefault();
    onSave(urlInput);
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 bg-slate-900/50 backdrop-blur-xs flex items-center justify-center p-4">
      <div className="bg-white border border-slate-200 rounded-xl shadow-xl max-w-md w-full p-6 space-y-4 animate-fade-in">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2 text-slate-900 font-bold text-sm">
            <Server className="w-4 h-4 text-blue-600" />
            <span>Configure Backend API URL</span>
          </div>
          <button onClick={onClose} className="text-slate-400 hover:text-slate-600">
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-1.5">
            <label className="text-xs font-semibold text-slate-700 block">
              Backend Endpoint URL (Render or Localhost)
            </label>
            <input
              type="text"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              placeholder={DEFAULT_RENDER_API}
              className="w-full text-xs bg-slate-50 border border-slate-200 rounded-lg px-3 py-2 outline-none focus:border-blue-500"
            />
            <p className="text-[11px] text-slate-500">
              Default Render Backend: <span className="font-mono">{DEFAULT_RENDER_API}</span>. Leave empty to reset to environment default.
            </p>
          </div>

          <div className="flex items-center justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={() => {
                onSave("");
                onClose();
              }}
              className="px-3 py-1.5 rounded-lg text-xs font-semibold text-slate-600 hover:bg-slate-100 transition"
            >
              Reset Default
            </button>
            <button
              type="submit"
              className="px-4 py-1.5 rounded-lg text-xs font-semibold bg-blue-600 hover:bg-blue-700 text-white transition"
            >
              Save &amp; Reconnect
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
