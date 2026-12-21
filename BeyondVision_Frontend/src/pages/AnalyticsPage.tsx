import React, { useEffect, useState } from "react";
import { AlertTriangle, BarChart3, CheckCircle2, ShieldAlert } from "lucide-react";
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
  const [ppeReport, setPpeReport] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [showRawReport, setShowRawReport] = useState(false);

  useEffect(() => {
    Promise.allSettled([
      apiGet<any>("/api/audio/overview"),
      apiGet<any>("/api/video/overview"),
      apiGet<any>("/api/text/overview"),
      apiGet<any>("/api/sensor/overview?test_pct=20"),
      apiGet<any>("/media/yolo_plots/ppe_detection/ppe_evaluation_report.json"),
    ])
      .then((results) => {
        const [aRes, vRes, tRes, sRes, ppeRes] = results;
        const failures: string[] = [];
        if (aRes.status === "fulfilled") setAudio(aRes.value);
        else failures.push(`Audio (${aRes.reason?.message || "request failed"})`);
        if (vRes.status === "fulfilled") setVideo(vRes.value);
        else failures.push(`Video (${vRes.reason?.message || "request failed"})`);
        if (tRes.status === "fulfilled") setText(tRes.value);
        else failures.push(`Text (${tRes.reason?.message || "request failed"})`);
        if (sRes.status === "fulfilled") setSensor(sRes.value);
        else failures.push(`Sensor (${sRes.reason?.message || "request failed"})`);
        if (ppeRes.status === "fulfilled") setPpeReport(ppeRes.value);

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

  const ppeEval = video?.ppe_metrics?.evaluation;
  const ppeTrainFinal = video?.ppe_metrics?.final_metrics;
  const ppeValOverall = ppeReport?.splits?.val?.overall ?? ppeEval?.val_overall;
  const ppeTestOverall = ppeReport?.splits?.test?.overall ?? ppeEval?.test_overall;
  const ppeValClasses: any[] = ppeReport?.splits?.val?.per_class || [];
  const ppeTestClasses: any[] = ppeReport?.splits?.test?.per_class || [];
  const ppeTestSmall = ppeReport?.splits?.test?.small_object_analysis?.area_buckets;
  const ppeLimitations: string[] = ppeReport?.explicit_limitations || ppeEval?.limitations || [];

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
      name: "Video (Sports mAP50)",
      score: pctValue(video?.yolo_metrics?.final_metrics?.mAP50),
    },
    {
      name: "Video (PPE Val mAP50)",
      score: pctValue(ppeValOverall?.mAP50),
    },
    {
      name: "Video (PPE Test mAP50)",
      score: pctValue(ppeTestOverall?.mAP50),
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
              <BarChart data={benchmarkChart} margin={{ top: 8, right: 12, left: 16, bottom: 24 }}>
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
            <h3 className="text-base font-bold">Video Module — Sports YOLOv11n Report</h3>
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

      {/* Experimental Lab PPE YOLOv11n Sequence-Disjoint Evaluation */}
      <GlassCard className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <ShieldAlert className="h-5 w-5 shrink-0 text-amber-400" />
            <h3 className="text-base font-bold text-[var(--text-primary)]">
              Video Module — Lab PPE YOLOv11n (Experimental Epoch 15 Checkpoint)
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="amber">Experimental · Not Production-Ready</Badge>
            <Badge variant="neutral">9 / 10 Classes Evaluated Unseen</Badge>
          </div>
        </div>

        <p className="text-xs text-[var(--text-secondary)]">
          {ppeEval?.checkpoint_note ||
            "Experimental Epoch 15 checkpoint (sequence-disjoint evaluation). Training progress, validation, and held-out test metrics are reported separately."}
        </p>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-3 text-xs">
          <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 space-y-1.5">
            <div className="font-semibold text-[var(--text-primary)]">
              Training Log (`results.csv` Epoch {ppeTrainFinal?.epoch ?? ppeReport?.training_summary?.epochs_completed ?? "N/A"})
            </div>
            <div className="text-[var(--text-muted)]">
              In-loop Val mAP@50: <strong className="text-[var(--text-primary)]">{fmtPct(ppeTrainFinal?.mAP50, 1)}</strong> · Best CSV mAP@50:{" "}
              <strong className="text-[var(--text-primary)]">{fmtPct(ppeReport?.training_summary?.best_val_mAP50_from_csv, 1)}</strong>
            </div>
            <div className="text-[var(--text-muted)]">
              P: {fmtPct(ppeTrainFinal?.precision, 1)} · R: {fmtPct(ppeTrainFinal?.recall, 1)} · mAP@50-95: {fmtPct(ppeTrainFinal?.mAP50_95, 1)}
            </div>
          </div>

          <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 space-y-1.5">
            <div className="font-semibold text-[var(--text-primary)]">
              Validation Split (Sequence 019 · 45 imgs)
            </div>
            <div className="text-[var(--text-muted)]">
              mAP@50: <strong className="text-cyan-400">{fmtPct(ppeValOverall?.mAP50, 2)}</strong> · mAP@50-95:{" "}
              <strong className="text-[var(--text-primary)]">{fmtPct(ppeValOverall?.mAP50_95, 2)}</strong>
            </div>
            <div className="text-[var(--text-muted)]">
              P: {fmtPct(ppeValOverall?.precision, 2)} · R: {fmtPct(ppeValOverall?.recall, 2)}
            </div>
          </div>

          <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 space-y-1.5">
            <div className="font-semibold text-[var(--text-primary)]">
              Held-Out Test Split (Sequence 001 · 29 imgs)
            </div>
            <div className="text-[var(--text-muted)]">
              mAP@50: <strong className="text-emerald-400">{fmtPct(ppeTestOverall?.mAP50, 2)}</strong> · mAP@50-95:{" "}
              <strong className="text-[var(--text-primary)]">{fmtPct(ppeTestOverall?.mAP50_95, 2)}</strong>
            </div>
            <div className="text-[var(--text-muted)]">
              P: {fmtPct(ppeTestOverall?.precision, 2)} · R: {fmtPct(ppeTestOverall?.recall, 2)}
            </div>
          </div>
        </div>

        {ppeTestSmall && (
          <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 text-xs text-[var(--text-secondary)]">
            <strong className="text-[var(--text-primary)]">Test Small-Object Sensitivity (`conf=0.25, IoU=0.5`): </strong>
            Small (&lt;32² px): {fmtPct(ppeTestSmall["small (<32^2 px)"]?.recall_conf25, 1)} (
            {ppeTestSmall["small (<32^2 px)"]?.tp_iou50_conf25 ?? "N/A"}/{ppeTestSmall["small (<32^2 px)"]?.targets ?? "N/A"}) · Medium:{" "}
            {fmtPct(ppeTestSmall["medium (32^2..96^2 px)"]?.recall_conf25, 1)} · Large:{" "}
            {fmtPct(ppeTestSmall["large (>=96^2 px)"]?.recall_conf25, 1)}
          </div>
        )}

        {ppeTestClasses.length > 0 ? (
          <div className="overflow-x-auto rounded-xl border border-[var(--border-glass)]">
            <table className="w-full min-w-[640px] text-left text-xs">
              <thead className="bg-white/5 text-[var(--text-muted)]">
                <tr>
                  <th className="px-3 py-2 font-semibold">Class</th>
                  <th className="px-3 py-2 font-semibold">Val Boxes</th>
                  <th className="px-3 py-2 font-semibold">Val mAP@50</th>
                  <th className="px-3 py-2 font-semibold">Test Boxes</th>
                  <th className="px-3 py-2 font-semibold">Test P / R</th>
                  <th className="px-3 py-2 font-semibold">Test mAP@50</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-glass)]">
                {ppeTestClasses.map((tc: any) => {
                  const vc = ppeValClasses.find((v: any) => v.class_name === tc.class_name);
                  const unvalidated = tc.target_boxes === 0 && (vc?.target_boxes ?? 0) === 0;
                  const weakTest = typeof tc.mAP50 === "number" && tc.mAP50 < 0.6;
                  return (
                    <tr key={tc.class_name} className={unvalidated ? "bg-amber-500/10" : ""}>
                      <td className="px-3 py-2 font-medium text-[var(--text-primary)]">
                        {tc.class_name}
                        {unvalidated && (
                          <span className="ml-2 inline-block rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                            0 unseen targets
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2 text-[var(--text-secondary)]">{vc?.target_boxes ?? "N/A"}</td>
                      <td className="px-3 py-2 text-[var(--text-secondary)]">{fmtPct(vc?.mAP50, 1)}</td>
                      <td className="px-3 py-2 text-[var(--text-secondary)]">{tc.target_boxes ?? "N/A"}</td>
                      <td className="px-3 py-2 text-[var(--text-secondary)]">
                        {fmtPct(tc.precision, 1)} / {fmtPct(tc.recall, 1)}
                      </td>
                      <td className={`px-3 py-2 font-semibold ${weakTest ? "text-amber-300" : "text-[var(--text-primary)]"}`}>
                        {fmtPct(tc.mAP50, 1)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 text-xs text-[var(--text-muted)]">
            Detailed per-class PPE evaluation report JSON unavailable (N/A); summary metrics above remain grounded in available overview data.
          </div>
        )}

        {ppeLimitations.length > 0 && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs space-y-1">
            <div className="flex items-center gap-1.5 font-semibold text-amber-300">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
              Known PPE Class &amp; Evaluation Limitations
            </div>
            <ul className="list-disc pl-5 space-y-0.5 text-[var(--text-secondary)]">
              {ppeLimitations.map((lim: string, i: number) => (
                <li key={i}>{lim}</li>
              ))}
              <li>
                Small unseen violation sets on held-out Test (No Glasses: 3 boxes, mAP@50 53.7%; No Mask: 6 boxes, Recall 16.2%, mAP@50 32.8%) and Shoes/Mask do not verify chemical footwear compliance or N95 respirator standards.
              </li>
            </ul>
          </div>
        )}
      </GlassCard>
    </div>
  );
}
