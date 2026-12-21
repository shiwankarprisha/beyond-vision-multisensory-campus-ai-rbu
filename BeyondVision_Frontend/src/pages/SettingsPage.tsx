import React, { useEffect, useState } from "react";
import { Check, Info, Moon, Save, Server, Sun } from "lucide-react";
import { apiGet, apiPost } from "../lib/api";
import { Badge, GlassCard, LoadingPanel, SectionHeader } from "../components/UI";

export function SettingsPage({
  theme,
  toggleTheme,
}: {
  theme: "dark" | "light";
  toggleTheme: () => void;
}) {
  const [settings, setSettings] = useState<any | null>(null);
  const [health, setHealth] = useState<any | null>(null);
  const [saving, setSaving] = useState(false);
  const [savedToast, setSavedToast] = useState(false);

  useEffect(() => {
    Promise.all([apiGet<any>("/api/settings"), apiGet<any>("/api/health")])
      .then(([s, h]) => {
        setSettings(s);
        setHealth(h);
      })
      .catch(() => {});
  }, []);

  const handleSave = async () => {
    if (!settings) return;
    setSaving(true);
    try {
      const updated = await apiPost<any>("/api/settings", settings);
      setSettings(updated);
      setSavedToast(true);
      setTimeout(() => setSavedToast(false), 2000);
    } finally {
      setSaving(false);
    }
  };

  if (!settings) return <LoadingPanel label="Loading settings..." />;

  return (
    <div className="space-y-6 max-w-4xl">
      <SectionHeader
        title="Platform Settings"
        subtitle="Manage local preference values and inspect FastAPI backend status."
        right={
          <Badge variant={health?.status === "ok" ? "emerald" : "rose"}>
            <Server className="h-3 w-3" />
            Backend: {health?.status || "unknown"}
          </Badge>
        }
      />

      <GlassCard className="space-y-5">
        <div
          role="note"
          className="flex items-start gap-2.5 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-[var(--text-primary)]"
        >
          <Info className="h-4 w-4 shrink-0 text-amber-400 mt-0.5" />
          <div className="space-y-0.5">
            <div className="font-semibold">Local Preference Storage Notice (Prototype Boundary)</div>
            <p className="text-[var(--text-secondary)]">
              The Whisper model, YOLO confidence, video frame sampling interval, and Text RAG Top-K fields below are saved locally in runtime preferences only and are not connected to active module inference defaults. Adjust per-run options directly inside Audio, Video, or Text modules when supported.
            </p>
          </div>
        </div>

        <div className="flex items-center justify-between gap-3 border-b border-[var(--border-glass)] pb-4">
          <div>
            <h3 className="text-sm font-bold text-[var(--text-primary)]">Interface Theme</h3>
            <p className="text-xs text-[var(--text-muted)]">
              Switch between futuristic dark glassmorphism and light theme
            </p>
          </div>
          <button
            onClick={toggleTheme}
            className="inline-flex items-center gap-2 rounded-xl border border-[var(--border-glass)] bg-white/5 px-4 py-2 text-xs font-semibold cursor-pointer"
          >
            {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            {theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode"}
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 text-xs">
          <label className="space-y-1">
            <span className="font-semibold text-[var(--text-secondary)]">
              Default Whisper Model
            </span>
            <select
              value={settings.whisper_model}
              onChange={(e) => setSettings({ ...settings, whisper_model: e.target.value })}
              className="w-full rounded-xl border border-[var(--border-glass)] bg-[var(--bg-secondary)] px-3 py-2"
            >
              <option value="tiny">tiny</option>
              <option value="base">base</option>
              <option value="small">small</option>
              <option value="medium">medium</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="font-semibold text-[var(--text-secondary)]">
              YOLOv11 Confidence Threshold ({settings.yolo_confidence})
            </span>
            <input
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={settings.yolo_confidence}
              onChange={(e) =>
                setSettings({ ...settings, yolo_confidence: Number(e.target.value) })
              }
              className="w-full mt-2"
            />
          </label>

          <label className="space-y-1">
            <span className="font-semibold text-[var(--text-secondary)]">
              Video Frame Sampling Interval (seconds)
            </span>
            <input
              type="number"
              min="0.5"
              max="10"
              step="0.5"
              value={settings.video_frame_interval_s}
              onChange={(e) =>
                setSettings({ ...settings, video_frame_interval_s: Number(e.target.value) })
              }
              className="w-full rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-2"
            />
          </label>

          <label className="space-y-1">
            <span className="font-semibold text-[var(--text-secondary)]">
              Text RAG Top-K Chunks
            </span>
            <input
              type="number"
              min="1"
              max="12"
              value={settings.text_top_k}
              onChange={(e) => setSettings({ ...settings, text_top_k: Number(e.target.value) })}
              className="w-full rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-2"
            />
          </label>
        </div>

        <div className="flex items-center gap-3 pt-2">
          <button
            onClick={handleSave}
            disabled={saving}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 px-5 py-2.5 text-xs font-semibold text-white cursor-pointer"
          >
            {savedToast ? <Check className="h-4 w-4" /> : <Save className="h-4 w-4" />}
            {savedToast ? "Settings Saved" : saving ? "Saving..." : "Save Configuration"}
          </button>
        </div>
      </GlassCard>
    </div>
  );
}
