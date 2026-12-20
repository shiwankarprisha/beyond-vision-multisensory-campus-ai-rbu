import React, { useEffect, useState } from "react";
import { Award, BarChart3, CheckCircle2 } from "lucide-react";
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
import { Badge, GlassCard, LoadingPanel, SectionHeader } from "../components/UI";

export function AnalyticsPage() {
  const [audio, setAudio] = useState<any | null>(null);
  const [video, setVideo] = useState<any | null>(null);
  const [text, setText] = useState<any | null>(null);
  const [sensor, setSensor] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [showRawReport, setShowRawReport] = useState(false);

  useEffect(() => {
    Promise.allSettled([
      apiGet<any>("/api/audio/overview"),
      apiGet<any>("/api/video/overview"),
      apiGet<any>("/api/text/overview"),
      apiGet<any>("/api/sensor/overview?test_pct=20"),
    ])
      .then((results) => {
        const [aRes, vRes, tRes, sRes] = results;
        const failures: string[] = [];
        if (aRes.status === "fulfilled") setAudio(aRes.value);
        else failures.push(`Audio (${aRes.reason?.message || "request failed"})`);
        if (vRes.status === "fulfilled") setVideo(vRes.value);
        else failures.push(`Video (${vRes.reason?.message || "request failed"})`);
        if (tRes.status === "fulfilled") setText(tRes.value);
        else failures.push(`Text (${tRes.reason?.message || "request failed"})`);
        if (sRes.status === "fulfilled") setSensor(sRes.value);
        else failures.push(`Sensor (${sRes.reason?.message || "request failed"})`);

        if (failures.length > 0) {
          setErrorMsg(`Unable to load some evaluation reports: ${failures.join("; ")}`);
        }
      })
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <LoadingPanel label="Aggregating evaluation reports across all 4 modules..." />;

  const pctValue = (v: unknown, scale100 = true): number | null => {
    if (typeof v !== "number" || !Number.isFinite(v)) return null;
    return Number((scale100 ? v * 100 : v).toFixed(1));
  };

  const fmtPct = (v: unknown, decimals = 1, scale100 = true): string => {
    if (typeof v !== "number" || !Number.isFinite(v)) return "N/A";
    return `${(scale100 ? v * 100 : v).toFixed(decimals)}%`;
  };

  const benchmarkChart = [
    {
      name: "Audio (Interview Acc)",
      score: pctValue(audio?.wer_evaluations?.[0]?.accuracy_percent, false),
    },
    {
      name: "Audio (Pres. Acc)",
      score: pctValue(audio?.wer_evaluations?.[1]?.accuracy_percent, false),
    },
    {
      name: "Video (YOLO mAP50)",
      score: pctValue(video?.yolo_metrics?.final_metrics?.mAP50),
    },
    {
      name: "Text (Recall@5)",
      score: pctValue(text?.evaluation_summary?.qa?.recall_at_5),
    },
    {
      name: "Text (Citation Acc)",
      score: pctValue(text?.evaluation_summary?.qa?.citation_accuracy),
    },
    {
      name: "Sensor (RF Accuracy)",
      score: pctValue(sensor?.evaluation?.accuracy),
    },
  ].filter((item): item is { name: string; score: number } => item.score !== null);

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Analytics & Evaluation Reports"
        subtitle="Verified quantitative benchmarks directly from all four trained module evaluations."
        right={<Badge variant="emerald">Real Evaluation Outputs</Badge>}
      />

      {errorMsg && (
        <GlassCard role="alert" className="border-rose-500/40 bg-rose-500/10 text-sm text-rose-300">
          {errorMsg}
        </GlassCard>
      )}

      <GlassCard>
        <div className="flex items-center gap-2 mb-4">
          <BarChart3 className="h-5 w-5 text-violet-400" />
          <h3 className="text-base font-bold text-[var(--text-primary)]">
            Cross-Modality Model Accuracy & Retrieval Benchmarks (%)
          </h3>
        </div>
        {benchmarkChart.length === 0 ? (
          <div className="flex h-44 items-center justify-center rounded-xl border border-[var(--border-glass)] bg-white/5 text-xs text-[var(--text-muted)]">
            No benchmark metrics are currently available (N/A).
          </div>
        ) : (
          <div className="h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={benchmarkChart} margin={{ top: 8, right: 12, left: 0, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis
                  dataKey="name"
                  stroke="#94a3b8"
                  fontSize={11}
                  interval={0}
                  angle={-15}
                  textAnchor="end"
                  height={58}
                />
                <YAxis stroke="#94a3b8" domain={[0, 100]} fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderRadius: "12px", color: "#f8fafc" }} />
                <Bar dataKey="score" name="Score (%)" fill="#8b5cf6" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </GlassCard>

      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        <GlassCard className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-bold">Audio Module — WER Report</h3>
            <Badge variant="cyan">Whisper small</Badge>
          </div>
          {(audio?.wer_evaluations || []).length === 0 ? (
            <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 text-xs text-[var(--text-muted)]">
              Audio WER evaluation data unavailable (N/A).
            </div>
          ) : (
            (audio?.wer_evaluations || []).map((w: any) => (
              <div key={w.id} className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 text-xs">
                <div className="flex justify-between font-semibold">
                  <span>{w.id} ({w.window})</span>
                  <span className="text-emerald-400">WER: {w.wer_percent}%</span>
                </div>
                <div className="text-[var(--text-muted)] mt-1">
                  Ref words: {w.ref_words} · Substitutions: {w.substitutions} · Deletions: {w.deletions} · Insertions: {w.insertions}
                </div>
              </div>
            ))
          )}
        </GlassCard>

        <GlassCard className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-bold">Video Module — YOLOv11n Report</h3>
            <Badge variant="blue">20 Epochs</Badge>
          </div>
          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <div className="rounded-xl bg-white/5 p-3">
              <div className="text-[var(--text-muted)]">Precision</div>
              <div className="text-lg font-bold">
                {fmtPct(video?.yolo_metrics?.final_metrics?.precision, 2)}
              </div>
            </div>
            <div className="rounded-xl bg-white/5 p-3">
              <div className="text-[var(--text-muted)]">Recall</div>
              <div className="text-lg font-bold">
                {fmtPct(video?.yolo_metrics?.final_metrics?.recall, 2)}
              </div>
            </div>
            <div className="rounded-xl bg-white/5 p-3">
              <div className="text-[var(--text-muted)]">mAP@50</div>
              <div className="text-lg font-bold">
                {fmtPct(video?.yolo_metrics?.final_metrics?.mAP50, 2)}
              </div>
            </div>
            <div className="rounded-xl bg-white/5 p-3">
              <div className="text-[var(--text-muted)]">mAP@50-95</div>
              <div className="text-lg font-bold">
                {fmtPct(video?.yolo_metrics?.final_metrics?.mAP50_95, 2)}
              </div>
            </div>
          </div>
        </GlassCard>

        <GlassCard className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-base font-bold">Text Module — 22-Case RAG Report</h3>
            <div className="flex items-center gap-2">
              <Badge variant="purple">FAISS + FLAN-T5</Badge>
              <button
                onClick={() => setShowRawReport((v) => !v)}
                className="rounded-lg border border-[var(--border-glass)] bg-white/5 px-2.5 py-1 text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                {showRawReport ? "Table View" : "Raw MD"}
              </button>
            </div>
          </div>

          {!showRawReport ? (
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <div className="rounded-xl bg-white/5 p-3">
                <div className="text-[var(--text-muted)]">Q&amp;A Recall@5</div>
                <div className="text-lg font-bold">
                  {fmtPct(text?.evaluation_summary?.qa?.recall_at_5, 1)}
                </div>
              </div>
              <div className="rounded-xl bg-white/5 p-3">
                <div className="text-[var(--text-muted)]">Q&amp;A Faithfulness</div>
                <div className="text-lg font-bold">
                  {fmtPct(text?.evaluation_summary?.qa?.faithfulness, 1)}
                </div>
              </div>
              <div className="rounded-xl bg-white/5 p-3">
                <div className="text-[var(--text-muted)]">Summary Coverage</div>
                <div className="text-lg font-bold">
                  {fmtPct(text?.evaluation_summary?.summarization?.concept_coverage, 1)}
                </div>
              </div>
              <div className="rounded-xl bg-white/5 p-3">
                <div className="text-[var(--text-muted)]">Cross-Doc Recall</div>
                <div className="text-lg font-bold">
                  {fmtPct(text?.evaluation_summary?.cross_doc?.multi_source_recall, 1)}
                </div>
              </div>
            </div>
          ) : (
            <div className="max-h-56 overflow-y-auto rounded-xl border border-[var(--border-glass)] bg-black/20 p-3 font-mono text-[11px] whitespace-pre-wrap text-[var(--text-secondary)]">
              {text?.evaluation_report_md || "Evaluation report unavailable."}
            </div>
          )}
        </GlassCard>

        <GlassCard className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-bold">Sensor Module — Random Forest Report</h3>
            <Badge variant="emerald">20% Time-Split</Badge>
          </div>
          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <div className="rounded-xl bg-white/5 p-3">
              <div className="text-[var(--text-muted)]">Accuracy</div>
              <div className="text-lg font-bold">
                {fmtPct(sensor?.evaluation?.accuracy, 1)}
              </div>
            </div>
            <div className="rounded-xl bg-white/5 p-3">
              <div className="text-[var(--text-muted)]">Occupied Precision</div>
              <div className="text-lg font-bold">
                {fmtPct(sensor?.evaluation?.precision_occupied, 1)}
              </div>
            </div>
            <div className="rounded-xl bg-white/5 p-3">
              <div className="text-[var(--text-muted)]">Occupied Recall</div>
              <div className="text-lg font-bold">
                {fmtPct(sensor?.evaluation?.recall_occupied, 1)}
              </div>
            </div>
            <div className="rounded-xl bg-white/5 p-3">
              <div className="text-[var(--text-muted)]">People Count Acc</div>
              <div className="text-lg font-bold">
                {fmtPct(sensor?.evaluation?.count_accuracy, 1)}
              </div>
            </div>
          </div>
          <div className="flex items-center gap-1.5 text-xs text-emerald-300">
            <CheckCircle2 className="h-4 w-4" />
            {typeof sensor?.counts?.test_rows_evaluated === "number"
              ? `Evaluated chronologically on last ${sensor.counts.test_rows_evaluated.toLocaleString()} rows`
              : "Sensor evaluation row count unavailable (N/A)"}
          </div>
        </GlassCard>
      </div>
    </div>
  );
}
