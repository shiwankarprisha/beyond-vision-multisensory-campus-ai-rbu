import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  AudioLines,
  BrainCircuit,
  Cpu,
  Database,
  FileText,
  Layers,
  Upload,
  Video,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiGet } from "../lib/api";
import { Badge, GlassCard, LoadingPanel, SectionHeader, StatCard } from "../components/UI";

export function OverviewPage() {
  const [data, setData] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();

  useEffect(() => {
    apiGet<any>("/api/overview")
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  if (error) {
    return (
      <GlassCard className="border-rose-500/30 text-rose-300">
        Failed to load backend overview: {error}
      </GlassCard>
    );
  }
  if (!data) return <LoadingPanel label="Connecting to Beyond Vision AI backend..." />;

  const m = data.modalities;
  const chartData = [
    { modality: "Audio", artifacts: m.audio.transcripts + m.audio.summaries, raw: m.audio.recordings },
    {
      modality: "Video",
      artifacts: m.video.lectures + m.video.analyses_run,
      raw: m.video.yolo_images + (m.video.ppe_eval_images ?? 0),
    },
    { modality: "Text", artifacts: m.text.chunks, raw: m.text.documents },
    { modality: "Sensor", artifacts: m.sensor.anomalies, raw: Math.round(m.sensor.records / 100) },
  ];

  const ppeValPct =
    typeof m.video.ppe_val_map50 === "number" ? `${(m.video.ppe_val_map50 * 100).toFixed(1)}%` : "N/A";
  const ppeTestPct =
    typeof m.video.ppe_test_map50 === "number" ? `${(m.video.ppe_test_map50 * 100).toFixed(1)}%` : "N/A";

  const cards = [
    {
      title: "Audio Intelligence",
      icon: AudioLines,
      accent: "from-cyan-500 to-blue-600",
      route: "/dashboard/audio",
      status: m.audio.status,
      desc: "Preprocesses recordings (16 kHz mono), transcribes with Whisper, summarizes topics, and runs WER evaluation.",
      datasetInfo: `${m.audio.recordings} recordings · ${m.audio.transcripts} transcripts · ${m.audio.summaries} summaries`,
      modelInfo: m.audio.model,
      metric: `WER: ${m.audio.wer_best}`,
      extraNote: null as string | null,
    },
    {
      title: "Video Intelligence",
      icon: Video,
      accent: "from-blue-500 to-indigo-600",
      route: "/dashboard/video",
      status: m.video.status,
      desc: "Sports YOLOv11n detection, Experimental Lab PPE YOLOv11n (Epoch 15), and MIT lecture transcript/FAISS Q&A.",
      datasetInfo: `${m.video.yolo_images} Sports imgs · ${m.video.ppe_eval_images ?? 0} PPE valid/test imgs · ${m.video.lectures} lectures · ${m.video.analyses_run} analyses`,
      modelInfo: m.video.model,
      metric: m.video.map50 ? `Sports mAP50: ${(m.video.map50 * 100).toFixed(1)}%` : "Ready",
      extraNote: m.video.ppe_available
        ? `Lab PPE (Exp. Epoch 15): Val ${ppeValPct} · Test ${ppeTestPct} mAP50 — advisory only; No Gloves has 0 unseen eval targets.`
        : null,
    },
    {
      title: "Text Intelligence",
      icon: FileText,
      accent: "from-violet-500 to-purple-600",
      route: "/dashboard/text",
      status: m.text.status,
      desc: "PyMuPDF/OCR extraction, BGE-small FAISS vector search, Map-Reduce summaries, and cross-document reasoning.",
      datasetInfo: `${m.text.documents} documents · ${m.text.chunks} indexed chunks`,
      modelInfo: m.text.model,
      metric: m.text.recall_at_5 ? `Recall@5: ${(m.text.recall_at_5 * 100).toFixed(0)}%` : "Indexed",
      extraNote: null as string | null,
    },
    {
      title: "Sensor Intelligence",
      icon: Activity,
      accent: "from-emerald-500 to-teal-600",
      route: "/dashboard/sensor",
      status: m.sensor.status,
      desc: "Dataset-based UCI Room Occupancy analytics across Temp, Light, Sound, CO2, and PIR motion sensors.",
      datasetInfo: `${m.sensor.records.toLocaleString()} readings · ${m.sensor.anomalies} threshold alerts`,
      modelInfo: m.sensor.model,
      metric: m.sensor.accuracy ? `Accuracy: ${(m.sensor.accuracy * 100).toFixed(1)}%` : "Trained",
      extraNote: null as string | null,
    },
  ];

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Welcome to Beyond Vision"
        subtitle="Your unified multi-sensory campus intelligence platform."
        right={
          <button
            onClick={() => navigate("/dashboard/assistant")}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-cyan-500 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-violet-600/25 hover:brightness-110 transition cursor-pointer"
          >
            <BrainCircuit className="h-4 w-4" />
            Open Cross-Modal AI
          </button>
        }
      />

      {/* Top Real KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Dataset Items"
          value={data.counts.total_dataset_items}
          sub="Across Audio, Video, Text & Sensor"
          icon={Database}
          accent="from-violet-500 to-indigo-600"
        />
        <StatCard
          label="Runtime Uploaded Files"
          value={data.counts.total_uploaded_files}
          sub="New files uploaded via UI"
          icon={Upload}
          accent="from-cyan-500 to-blue-600"
        />
        <StatCard
          label="Processed Artifacts"
          value={data.counts.total_processed_artifacts.toLocaleString()}
          sub="Transcripts, chunks, readings & frames"
          icon={Layers}
          accent="from-emerald-500 to-teal-600"
        />
        <StatCard
          label="Loaded AI Models"
          value={data.available_models.length}
          sub={`${data.cross_modal_history_count} Cross-Modal queries logged`}
          icon={Cpu}
          accent="from-fuchsia-500 to-purple-600"
        />
      </div>

      {/* Four Modality Cards */}
      <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
        {cards.map((c) => {
          const Icon = c.icon;
          return (
            <GlassCard
              key={c.title}
              className="flex flex-col justify-between transition hover:border-violet-400/40"
            >
              <div>
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <div
                      className={`flex h-11 w-11 items-center justify-center rounded-xl bg-gradient-to-br ${c.accent} text-white shadow-lg`}
                    >
                      <Icon className="h-5 w-5" />
                    </div>
                    <div>
                      <h3 className="text-lg font-bold text-[var(--text-primary)]">
                        {c.title}
                      </h3>
                      <div className="mt-0.5 flex items-center gap-2">
                        <Badge variant="emerald">{c.status}</Badge>
                        <Badge variant="purple">{c.metric}</Badge>
                      </div>
                    </div>
                  </div>
                </div>

                <p className="mt-3 text-sm text-[var(--text-secondary)]">{c.desc}</p>

                <div className="mt-4 space-y-1.5 rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 text-xs">
                  <div>
                    <span className="font-semibold text-[var(--text-primary)]">Dataset: </span>
                    <span className="text-[var(--text-secondary)]">{c.datasetInfo}</span>
                  </div>
                  <div>
                    <span className="font-semibold text-[var(--text-primary)]">Models: </span>
                    <span className="text-[var(--text-secondary)]">{c.modelInfo}</span>
                  </div>
                  {c.extraNote && (
                    <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-[var(--text-primary)]">
                      {c.extraNote}
                    </div>
                  )}
                </div>
              </div>

              <button
                onClick={() => navigate(c.route)}
                className="mt-4 inline-flex items-center justify-center gap-2 rounded-xl border border-violet-500/35 bg-violet-500/15 px-4 py-2.5 text-xs font-semibold text-violet-300 hover:bg-violet-500/25 transition cursor-pointer"
              >
                Open {c.title}
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </GlassCard>
          );
        })}
      </div>

      {/* Analytics + Cross-Modal Overview + Recent Activity */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <GlassCard className="lg:col-span-6">
          <h3 className="text-base font-bold text-[var(--text-primary)]">
            Modality-Wise Data & Processed Artifacts
          </h3>
          <p className="text-xs text-[var(--text-muted)] mb-4">
            Sensor raw count scaled ÷100 for side-by-side comparison.
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="modality" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "rgba(139,92,246,0.4)",
                    borderRadius: "12px",
                    color: "#f8fafc",
                  }}
                />
                <Bar dataKey="artifacts" name="Processed Artifacts" fill="#8b5cf6" radius={[6, 6, 0, 0]} />
                <Bar dataKey="raw" name="Dataset Units" fill="#06b6d4" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard className="lg:col-span-6 flex flex-col justify-between">
          <div>
            <h3 className="text-base font-bold text-[var(--text-primary)]">
              Available Models & Cross-Modal Fusion
            </h3>
            <p className="text-xs text-[var(--text-muted)] mb-3">
              Active backend models wired directly into Beyond Vision pipelines
            </p>
            <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
              {data.available_models.map((mod: any, idx: number) => (
                <div
                  key={idx}
                  className="flex items-center justify-between gap-3 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-2 text-xs"
                >
                  <div>
                    <span className="font-semibold text-[var(--text-primary)]">
                      {mod.name}
                    </span>
                    <p className="text-[11px] text-[var(--text-muted)]">{mod.role}</p>
                  </div>
                  <Badge variant="blue">{mod.modality}</Badge>
                </div>
              ))}
            </div>
            {data.settings_status?.note && (
              <p className="mt-3 text-[11px] text-[var(--text-muted)]">
                {data.settings_status.note}
              </p>
            )}
          </div>
        </GlassCard>
      </div>

      {/* Recent Activity */}
      <GlassCard>
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-base font-bold text-[var(--text-primary)]">
            Recent Processing Activity
          </h3>
          <Badge variant="neutral">{data.recent_activity.length} logged events</Badge>
        </div>
        {data.recent_activity.length === 0 ? (
          <p className="text-sm text-[var(--text-muted)]">
            No runtime processing events recorded yet. Upload a file or run a query in any module to log live activity.
          </p>
        ) : (
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {data.recent_activity.slice(0, 8).map((act: any) => (
              <div
                key={act.id}
                className="flex items-start justify-between gap-3 rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 text-xs"
              >
                <div>
                  <div className="flex items-center gap-2">
                    <Badge variant="cyan">{act.modality}</Badge>
                    <span className="font-semibold text-[var(--text-primary)]">{act.action}</span>
                  </div>
                  <p className="mt-1 text-[var(--text-secondary)]">{act.detail}</p>
                </div>
                <span className="text-[10px] text-[var(--text-muted)] shrink-0">
                  {new Date(act.timestamp).toLocaleTimeString()}
                </span>
              </div>
            ))}
          </div>
        )}
      </GlassCard>
    </div>
  );
}
