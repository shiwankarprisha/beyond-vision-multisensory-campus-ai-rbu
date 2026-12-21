import React, { useEffect, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import { motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  AudioLines,
  BrainCircuit,
  CheckCircle2,
  FileText,
  Layers,
  Loader2,
  Send,
  Sparkles,
  Trash2,
  Video,
} from "lucide-react";
import { apiDelete, apiGet, apiPost } from "../lib/api";
import { Badge, GlassCard, SectionHeader } from "../components/UI";

const MODALITY_OPTIONS = [
  { id: "audio", label: "Audio", icon: AudioLines, color: "border-cyan-500/50 bg-cyan-500/15 text-cyan-300" },
  { id: "video", label: "Video", icon: Video, color: "border-blue-500/50 bg-blue-500/15 text-blue-300" },
  { id: "text", label: "Text", icon: FileText, color: "border-violet-500/50 bg-violet-500/15 text-violet-300" },
  { id: "sensor", label: "Sensor", icon: Activity, color: "border-emerald-500/50 bg-emerald-500/15 text-emerald-300" },
];

const SUGGESTED_PROMPTS = [
  {
    label: "Audio + Text",
    modalities: ["audio", "text"],
    prompt: "Compare the topics explained in the lecture/presentation audio with the official campus documents.",
  },
  {
    label: "Video + Text",
    modalities: ["video", "text"],
    prompt: "Compare the MIT 6.0001 lecture video explanations of variables and branching with the lecture PDF slides.",
  },
  {
    label: "Lab PPE + OSHA",
    modalities: ["video", "text"],
    prompt: "Compare stored Lab PPE YOLO observations (gloves, lab coat, glasses, mask, shoes) with referenced OSHA 3404 laboratory safety guidance.",
  },
  {
    label: "Audio + Video",
    modalities: ["audio", "video"],
    prompt: "Connect MS Excel analytical interview skills from audio recordings with Python programming basics in MIT 6.0001 Lecture 1 video.",
  },
  {
    label: "Sensor + Text",
    modalities: ["sensor", "text"],
    prompt: "Compare the room sensor CO2 and temperature peaks with laboratory safety guidance in OSHA 3404.",
  },
  {
    label: "All 4 Modalities",
    modalities: ["audio", "video", "text", "sensor"],
    prompt: "Combine available audio, video, document, and sensor findings to summarize campus activity, lectures, and safety insights.",
  },
];

export function AssistantPage() {
  const location = useLocation();
  const [selectedModalities, setSelectedModalities] = useState<string[]>([
    "audio",
    "video",
    "text",
    "sensor",
  ]);
  const [messages, setMessages] = useState<any[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    apiGet<any[]>("/api/cross-modal/history")
      .then((hist) => setMessages(hist || []))
      .catch((err: any) => setErrorMsg(err?.message || "Failed to load assistant history."));
  }, []);

  useEffect(() => {
    const initialQuery = (location.state as any)?.initialQuery;
    if (initialQuery) {
      setInput(initialQuery);
    }
  }, [location.state]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const allSelected = selectedModalities.length === 4;

  const toggleModality = (id: string) => {
    setSelectedModalities((prev) => {
      if (prev.includes(id)) {
        return prev.length === 1 ? prev : prev.filter((m) => m !== id);
      }
      return [...prev, id];
    });
  };

  const selectAll = () => {
    setSelectedModalities(["audio", "video", "text", "sensor"]);
  };

  const handleSend = async (promptOverride?: string, modsOverride?: string[]) => {
    const q = (promptOverride ?? input).trim();
    const mods = modsOverride ?? selectedModalities;
    if (loading) return;
    if (q.length < 3) {
      setErrorMsg("Please enter a cross-modal question of at least 3 characters.");
      return;
    }
    setErrorMsg(null);

    if (modsOverride) setSelectedModalities(modsOverride);
    if (!promptOverride) setInput("");

    const optimisticUser = {
      id: `tmp_${Date.now()}`,
      role: "user",
      content: q,
      modalities: mods,
      timestamp: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUser]);
    setLoading(true);

    try {
      const reply = await apiPost<any>("/api/cross-modal/ask", {
        question: q,
        modalities: mods,
      });
      setMessages((prev) => [...prev, reply]);
    } catch (err: any) {
      setErrorMsg(err?.message || "Failed to retrieve cross-modal evidence.");
    } finally {
      setLoading(false);
    }
  };

  const handleClear = async () => {
    await apiDelete("/api/cross-modal/history").catch(() => {});
    setMessages([]);
  };

  return (
    <div className="space-y-5">
      <SectionHeader
        title="Beyond Vision AI Assistant"
        subtitle="Ask anything. Connect everything."
        right={
          <button
            onClick={handleClear}
            disabled={messages.length === 0}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3.5 py-2 text-xs font-medium text-[var(--text-secondary)] hover:text-rose-300 disabled:opacity-40 cursor-pointer"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear Conversation
          </button>
        }
      />

      {/* Modality Multi-Selector */}
      <GlassCard glow className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
            <Layers className="h-4 w-4 text-violet-400" />
            Select Modalities to Fuse
          </div>
          <button
            onClick={selectAll}
            className={`rounded-full border px-3 py-1 text-xs font-semibold transition cursor-pointer ${
              allSelected
                ? "border-violet-400 bg-violet-600 text-white"
                : "border-[var(--border-glass)] bg-white/5 text-[var(--text-secondary)]"
            }`}
          >
            All Sources ({selectedModalities.length}/4)
          </button>
        </div>

        <div className="flex flex-wrap gap-2.5">
          {MODALITY_OPTIONS.map((m) => {
            const Icon = m.icon;
            const active = selectedModalities.includes(m.id);
            return (
              <button
                key={m.id}
                onClick={() => toggleModality(m.id)}
                className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-semibold transition cursor-pointer ${
                  active
                    ? m.color
                    : "border-[var(--border-glass)] bg-white/5 text-[var(--text-muted)]"
                }`}
              >
                <Icon className="h-4 w-4" />
                {m.label}
              </button>
            );
          })}
        </div>

        {/* Suggested Cross-Modal Prompts */}
        <div className="pt-2 border-t border-[var(--border-glass)]">
          <div className="text-[11px] font-medium text-[var(--text-muted)] mb-2">
            Suggested Cross-Modal Reasoning Queries:
          </div>
          <div className="flex flex-wrap gap-2">
            {SUGGESTED_PROMPTS.map((sp) => (
              <button
                key={sp.label}
                onClick={() => handleSend(sp.prompt, sp.modalities)}
                className="rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-1.5 text-left text-[11px] text-[var(--text-secondary)] hover:border-violet-400/50 hover:text-[var(--text-primary)] transition cursor-pointer"
              >
                <span className="font-semibold text-violet-300">{sp.label}: </span>
                {sp.prompt.slice(0, 68)}...
              </button>
            ))}
          </div>
        </div>
      </GlassCard>

      {/* Conversation Feed */}
      <GlassCard className="flex flex-col min-h-[430px] max-h-[600px]">
        <div className="flex-1 overflow-y-auto space-y-4 pr-1 pb-4">
          {messages.length === 0 ? (
            <div className="flex h-72 flex-col items-center justify-center text-center px-4">
              <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-violet-600 to-cyan-500 text-white shadow-xl shadow-violet-500/25 mb-3">
                <BrainCircuit className="h-7 w-7" />
              </div>
              <h3 className="text-base font-bold text-[var(--text-primary)]">
                Cross-Modal Campus Reasoning Ready
              </h3>
              <p className="mt-1 max-w-md text-xs text-[var(--text-secondary)]">
                Select any combination of Audio, Video, Text, and Sensor sources above and ask a question—or pick a suggested cross-modal prompt.
              </p>
            </div>
          ) : (
            messages.map((msg) => (
              <motion.div
                key={msg.id}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
              >
                <div
                  className={`max-w-3xl rounded-2xl p-4 text-sm ${
                    msg.role === "user"
                      ? "bg-gradient-to-r from-violet-600/85 to-indigo-600/85 text-white shadow-lg"
                      : "border border-[var(--border-glass)] bg-white/5 text-[var(--text-primary)]"
                  }`}
                >
                  <div className="mb-1.5 flex flex-wrap items-center gap-2 text-[11px]">
                    <span className="font-bold flex items-center gap-1">
                      {msg.role === "assistant" && <Sparkles className="h-3.5 w-3.5 text-cyan-400" />}
                      {msg.role === "user" ? "You" : "Beyond Vision AI"}
                    </span>
                    {(msg.modalities || []).map((m: string) => (
                      <Badge key={m} variant={msg.role === "user" ? "neutral" : "purple"}>
                        {m}
                      </Badge>
                    ))}
                    {msg.latency_sec && (
                      <span
                        className="ml-auto text-[10px] text-[var(--text-muted)]"
                        title={
                          msg.retrieval_diagnostics?.stage_latency_sec
                            ? `Retrieval: ${msg.retrieval_diagnostics.stage_latency_sec.retrieval}s · Analysis: ${msg.retrieval_diagnostics.stage_latency_sec.analysis}s · Synthesis: ${msg.retrieval_diagnostics.stage_latency_sec.synthesis}s`
                            : undefined
                        }
                      >
                        {msg.latency_sec}s
                      </span>
                    )}
                  </div>

                  {msg.role === "assistant" && msg.synthesis ? (
                    <div className="space-y-3">
                      {(msg.evidence_sufficiency || msg.retrieval_diagnostics?.token_budget) && (
                        <div className="flex flex-wrap items-center gap-2 text-[11px]">
                          {msg.evidence_sufficiency && (
                            <Badge
                              variant={
                                msg.evidence_sufficiency.status === "sufficient"
                                  ? "emerald"
                                  : msg.evidence_sufficiency.status === "partial"
                                  ? "amber"
                                  : "rose"
                              }
                            >
                              Evidence:{" "}
                              {msg.evidence_sufficiency.status === "sufficient"
                                ? "Direct / Sufficient"
                                : msg.evidence_sufficiency.status === "partial"
                                ? "Partial / Indirect"
                                : "Insufficient"}
                            </Badge>
                          )}
                          {msg.retrieval_diagnostics?.token_budget && (
                            <Badge
                              variant={
                                msg.retrieval_diagnostics.token_budget.llm_skipped
                                  ? "neutral"
                                  : msg.retrieval_diagnostics.token_budget.synthesis_fallback
                                  ? "amber"
                                  : "cyan"
                              }
                            >
                              {msg.retrieval_diagnostics.token_budget.llm_skipped
                                ? "Refusal (Insufficient)"
                                : msg.retrieval_diagnostics.token_budget.synthesis_fallback
                                ? `Extractive Fallback${
                                    msg.retrieval_diagnostics.token_budget.fallback_reason
                                      ? ` · ${String(msg.retrieval_diagnostics.token_budget.fallback_reason).replace(/_/g, " ")}`
                                      : ""
                                  }`
                                : "FLAN-T5 Grounded"}
                            </Badge>
                          )}
                          {msg.evidence_sufficiency?.reason && (
                            <span className="text-[var(--text-secondary)]">
                              {msg.evidence_sufficiency.reason}
                            </span>
                          )}
                        </div>
                      )}

                      {(msg.evidence_sufficiency?.status === "insufficient" ||
                        (Array.isArray(msg.evidence_items) && msg.evidence_items.length === 0)) ? (
                        <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2.5 text-xs text-amber-200 flex items-start gap-2">
                          <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5 text-amber-300" />
                          <span>{msg.synthesis}</span>
                        </div>
                      ) : (
                        <div className="whitespace-pre-wrap leading-relaxed text-xs sm:text-sm font-medium text-[var(--text-primary)]">
                          {msg.synthesis}
                        </div>
                      )}

                      {/* Grounded Evidence Grouped by Modality with Observed vs Model Prediction Labels */}
                      {Array.isArray(msg.evidence_items) && msg.evidence_items.length > 0 && (
                        <div className="pt-2.5 border-t border-[var(--border-glass)] grid grid-cols-1 gap-2.5 sm:grid-cols-2 text-[11px]">
                          {(["audio", "video", "text", "sensor"] as const).map((modKey) => {
                            const modItems = msg.evidence_items.filter(
                              (it: any) => it.modality === modKey
                            );
                            if (!modItems.length) return null;
                            const styleMap: Record<string, { box: string; title: string; label: string }> = {
                              audio: {
                                box: "bg-cyan-500/10 border-cyan-500/25",
                                title: "text-cyan-300",
                                label: "Audio Evidence",
                              },
                              video: {
                                box: "bg-blue-500/10 border-blue-500/25",
                                title: "text-blue-300",
                                label: "Video & YOLO Evidence",
                              },
                              text: {
                                box: "bg-violet-500/10 border-violet-500/25",
                                title: "text-violet-300",
                                label: "Text Document Guidance",
                              },
                              sensor: {
                                box: "bg-emerald-500/10 border-emerald-500/25",
                                title: "text-emerald-300",
                                label: "Sensor / IoT Evidence",
                              },
                            };
                            const st = styleMap[modKey];
                            const kindBadge = (kind: string) => {
                              if (kind === "recorded_measurement" || kind === "dataset_statistic") {
                                return { label: "Observed Data", variant: "emerald" as const };
                              }
                              if (kind === "yolo_detection" || kind === "model_prediction") {
                                return { label: "Model Prediction", variant: "amber" as const };
                              }
                              if (kind === "ocr_document_chunk") {
                                return { label: "Document Guidance (OCR)", variant: "purple" as const };
                              }
                              if (kind === "document_chunk") {
                                return { label: "Document Guidance", variant: "purple" as const };
                              }
                              return { label: "Transcript Excerpt", variant: "cyan" as const };
                            };
                            return (
                              <div key={modKey} className={`rounded-xl border p-2.5 space-y-2 min-w-0 ${st.box}`}>
                                <div className={`font-semibold ${st.title}`}>
                                  {st.label} ({modItems.length})
                                </div>
                                {modItems.map((it: any, idx: number) => {
                                  const kb = kindBadge(it.evidence_kind);
                                  return (
                                    <div
                                      key={idx}
                                      className="rounded-lg bg-black/20 p-2 space-y-1 text-[var(--text-secondary)] min-w-0"
                                    >
                                      <div className="flex flex-wrap items-center justify-between gap-1">
                                        <span className="font-semibold text-[var(--text-primary)] truncate min-w-0 max-w-full">
                                          {it.source_label} ({it.source_locator})
                                        </span>
                                        <Badge variant={kb.variant}>{kb.label}</Badge>
                                      </div>
                                      <div className="line-clamp-3 text-[11px] leading-snug">
                                        {it.excerpt}
                                      </div>
                                      {it.evidence_kind === "yolo_detection" && it.metadata && (
                                        <div className="space-y-1 text-[10px]">
                                          <div className="text-amber-200">
                                            {it.metadata.model_type === "ppe" ? "Lab PPE YOLOv11n (Epoch 15)" : "YOLOv11n"} · Frames:{" "}
                                            {it.metadata.frames_sampled ?? 0} · Detections:{" "}
                                            {it.metadata.total_detections ?? 0} ·{" "}
                                            {it.metadata.origin === "test_fixture"
                                              ? "Test fixture"
                                              : "Stored YOLO analysis"}
                                          </div>
                                          {it.metadata.model_type === "ppe" && it.metadata.ppe_assessment && (
                                            <div className="rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-[var(--text-primary)] space-y-0.5">
                                              <div>
                                                <strong>Advisory status:</strong>{" "}
                                                {it.metadata.ppe_assessment.overall_status} (visual cue only; No Gloves unvalidated on unseen test)
                                              </div>
                                              {(it.metadata.ppe_assessment.conflict_resolutions?.length > 0 ||
                                                it.metadata.ppe_assessment.uncertainty_warnings?.length > 0) && (
                                                <div className="text-[var(--text-secondary)]">
                                                  Conflicts resolved to Uncertain:{" "}
                                                  {it.metadata.ppe_assessment.conflict_resolutions?.length ?? 0} · Warnings:{" "}
                                                  {it.metadata.ppe_assessment.uncertainty_warnings?.length ?? 0}
                                                </div>
                                              )}
                                              {it.metadata.osha_guidance?.citations?.length > 0 && (
                                                <div className="text-cyan-300">
                                                  Linked OSHA refs:{" "}
                                                  {it.metadata.osha_guidance.citations
                                                    .map((c: any) => `p.${c.page_number}`)
                                                    .join(", ")}
                                                </div>
                                              )}
                                            </div>
                                          )}
                                        </div>
                                      )}
                                      <div className="text-[10px] text-[var(--text-muted)] flex flex-wrap items-center gap-2">
                                        <span>
                                          {it.score_type}: {it.score}
                                        </span>
                                        {it.support_strength && (
                                          <span className="uppercase font-semibold">
                                            · {it.support_strength} support
                                          </span>
                                        )}
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            );
                          })}
                        </div>
                      )}

                      {/* Claim-Level Grounding & Citations */}
                      {Array.isArray(msg.evidence_claims) &&
                        msg.evidence_claims.length > 0 &&
                        Array.isArray(msg.evidence_claims[0]?.citations) && (
                          <div className="rounded-xl border border-[var(--border-glass)] bg-black/20 p-2.5 text-[11px] space-y-2 min-w-0">
                            <div className="font-semibold text-[var(--text-primary)] flex flex-wrap items-center justify-between gap-2">
                              <span>Claim-Level Grounding &amp; Citations ({msg.evidence_claims.length})</span>
                              {(() => {
                                const counts = msg.evidence_claims.reduce(
                                  (acc: { supported: number; partial: number; unsupported: number; insufficient: number }, cl: any) => {
                                    const st = String(cl?.support_status || "partially_supported");
                                    if (st === "supported") acc.supported += 1;
                                    else if (st === "partially_supported") acc.partial += 1;
                                    else if (st === "unsupported") acc.unsupported += 1;
                                    else acc.insufficient += 1;
                                    return acc;
                                  },
                                  { supported: 0, partial: 0, unsupported: 0, insufficient: 0 }
                                );
                                return (
                                  <span className="text-[10px] text-[var(--text-muted)] font-normal">
                                    Supported: {counts.supported} · Partial: {counts.partial} · Unsupported:{" "}
                                    {counts.unsupported}
                                    {counts.insufficient > 0 ? ` · Insufficient: ${counts.insufficient}` : ""}
                                  </span>
                                );
                              })()}
                            </div>
                            <div className="space-y-1.5">
                              {msg.evidence_claims.map((cl: any, idx: number) => {
                                const st = String(cl.support_status || "partially_supported");
                                const badgeVariant =
                                  st === "supported"
                                    ? ("emerald" as const)
                                    : st === "partially_supported"
                                    ? ("amber" as const)
                                    : st === "unsupported"
                                    ? ("rose" as const)
                                    : ("neutral" as const);
                                const badgeLabel =
                                  st === "supported"
                                    ? "Supported"
                                    : st === "partially_supported"
                                    ? "Partially supported"
                                    : st === "unsupported"
                                    ? "Unsupported"
                                    : "Insufficient evidence";
                                return (
                                  <div
                                    key={idx}
                                    className="rounded-lg border border-[var(--border-glass)] bg-white/5 p-2 space-y-1 min-w-0"
                                  >
                                    <div className="flex flex-wrap items-start justify-between gap-1.5">
                                      <span className="text-[var(--text-primary)] leading-snug flex-1 min-w-0 break-words">
                                        {cl.claim}
                                      </span>
                                      <Badge variant={badgeVariant}>{badgeLabel}</Badge>
                                    </div>
                                    {Array.isArray(cl.citations) && cl.citations.length > 0 ? (
                                      <div className="text-[10px] text-[var(--text-muted)] flex flex-wrap gap-x-2 gap-y-0.5">
                                        {cl.citations.map((cit: any, ci: number) => (
                                          <span key={ci} className="min-w-0 [overflow-wrap:anywhere]">
                                            • {cit.source_label} ({cit.source_locator}) · {cit.kind_category}
                                          </span>
                                        ))}
                                      </div>
                                    ) : (
                                      <div className="text-[10px] text-[var(--text-muted)]">
                                        No supporting source citation attached.
                                      </div>
                                    )}
                                  </div>
                                );
                              })}
                            </div>
                          </div>
                        )}

                      {/* Relationships, Potential Conflicts & Coverage Gaps */}
                      {((Array.isArray(msg.conflicts_or_gaps) && msg.conflicts_or_gaps.length > 0) ||
                        (Array.isArray(msg.coverage_notes) && msg.coverage_notes.length > 0) ||
                        (msg.modality_availability && Object.keys(msg.modality_availability).length > 0)) && (
                        <div className="rounded-xl border border-[var(--border-glass)] bg-black/20 p-2.5 text-[11px] space-y-1.5">
                          <div className="font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
                            <CheckCircle2 className="h-3.5 w-3.5 text-cyan-400" />
                            <span>Cross-Source Relationships, Conflicts &amp; Scope Notes</span>
                          </div>
                          {msg.modality_availability && Object.keys(msg.modality_availability).length > 0 && (
                            <div className="space-y-1.5 pb-1">
                              <div className="flex flex-wrap gap-1.5">
                                {Object.entries(msg.modality_availability).map(([modName, info]: [string, any]) => {
                                  const rawSt = String(info?.status || "unknown");
                                  const statusLabel =
                                    rawSt === "matched"
                                      ? `matched (${info?.count ?? 0})`
                                      : rawSt === "not_relevant"
                                      ? "not relevant to query"
                                      : rawSt === "below_threshold"
                                      ? "below relevance threshold"
                                      : rawSt === "unavailable"
                                      ? "unavailable"
                                      : rawSt.replace(/_/g, " ");
                                  return (
                                    <span
                                      key={modName}
                                      className="rounded-full border border-[var(--border-glass)] bg-white/5 px-2 py-0.5 text-[10px] text-[var(--text-secondary)]"
                                    >
                                      <span className="uppercase font-semibold">{modName}</span>: {statusLabel}
                                    </span>
                                  );
                                })}
                              </div>
                              {msg.modality_availability?.video?.stored_yolo_count === 0 && (
                                <div className="text-[10px] text-[var(--text-muted)]">
                                  Stored YOLO detections: none yet (run Video Intelligence on an image or video clip to include visual detections).
                                </div>
                              )}
                            </div>
                          )}
                          {(msg.conflicts_or_gaps || []).map((cg: any, i: number) => (
                            <div
                              key={i}
                              className={`flex items-start gap-1.5 ${
                                cg.severity === "warning" ? "text-amber-200" : "text-[var(--text-secondary)]"
                              }`}
                            >
                              {cg.severity === "warning" && (
                                <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5 text-amber-300" />
                              )}
                              <span>
                                <strong className="uppercase">{cg.type.replace("_", " ")}:</strong> {cg.summary}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ) : (
                    <>
                      <div className="whitespace-pre-wrap leading-relaxed text-xs sm:text-sm">
                        {msg.content}
                      </div>

                      {/* Legacy Source References Fallback */}
                      {msg.role === "assistant" && msg.sources && Object.keys(msg.sources).length > 0 && (
                        <div className="mt-3 pt-3 border-t border-[var(--border-glass)] grid grid-cols-1 gap-2 sm:grid-cols-2 text-[11px]">
                          {msg.sources.audio?.length > 0 && (
                            <div className="rounded-xl bg-cyan-500/10 border border-cyan-500/25 p-2.5">
                              <div className="font-semibold text-cyan-300 mb-1">
                                Audio References ({msg.sources.audio.length})
                              </div>
                              {msg.sources.audio.map((a: any, i: number) => (
                                <div key={i} className="text-[var(--text-secondary)] truncate">
                                  • {a.recording_id} [{a.time}] (score {a.score})
                                </div>
                              ))}
                            </div>
                          )}
                          {msg.sources.video?.length > 0 && (
                            <div className="rounded-xl bg-blue-500/10 border border-blue-500/25 p-2.5">
                              <div className="font-semibold text-blue-300 mb-1">
                                Video References ({msg.sources.video.length})
                              </div>
                              {msg.sources.video.map((v: any, i: number) => (
                                <div key={i} className="text-[var(--text-secondary)] truncate">
                                  • {v.title} [{v.time_range}]
                                </div>
                              ))}
                            </div>
                          )}
                          {msg.sources.text?.length > 0 && (
                            <div className="rounded-xl bg-violet-500/10 border border-violet-500/25 p-2.5">
                              <div className="font-semibold text-violet-300 mb-1">
                                Text References ({msg.sources.text.length})
                              </div>
                              {msg.sources.text.map((t: any, i: number) => (
                                <div key={i} className="text-[var(--text-secondary)] truncate">
                                  • {t.document_name} (p. {t.page_number})
                                </div>
                              ))}
                            </div>
                          )}
                          {msg.sources.sensor?.summary_findings?.length > 0 && (
                            <div className="rounded-xl bg-emerald-500/10 border border-emerald-500/25 p-2.5">
                              <div className="font-semibold text-emerald-300 mb-1">
                                Sensor Dataset Evidence
                              </div>
                              <div className="text-[var(--text-secondary)] truncate">
                                • {msg.sources.sensor.summary_findings[0]}
                              </div>
                            </div>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>
              </motion.div>
            ))
          )}

          {loading && (
            <div className="flex items-center gap-2.5 rounded-2xl border border-violet-500/30 bg-violet-500/10 px-4 py-3 text-xs text-violet-200 max-w-md">
              <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
              Retrieving & fusing evidence across {selectedModalities.join(", ")}...
            </div>
          )}
          <div ref={endRef} />
        </div>

        {/* Input Bar */}
        {errorMsg && (
          <div id="assistant-error" className="mt-2">
            <GlassCard role="alert" className="border-rose-500/40 bg-rose-500/10 py-2.5 text-xs text-rose-300">
              {errorMsg}
            </GlassCard>
          </div>
        )}
        <div className="mt-3 flex gap-2.5 border-t border-[var(--border-glass)] pt-3">
          <input
            aria-label="Cross-modal assistant question"
            aria-invalid={Boolean(errorMsg)}
            aria-describedby={errorMsg ? "assistant-error" : undefined}
            value={input}
            onChange={(e) => {
              setInput(e.target.value);
              if (errorMsg) setErrorMsg(null);
            }}
            onKeyDown={(e) => e.key === "Enter" && handleSend()}
            placeholder="Ask anything across Audio, Video, Text, and Sensor data..."
            className="flex-1 rounded-xl border border-[var(--border-glass)] bg-white/5 px-4 py-3 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-violet-500/60 focus:outline-none"
          />
          <button
            onClick={() => handleSend()}
            disabled={loading || !input.trim()}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-cyan-500 px-5 py-3 text-sm font-semibold text-white shadow-lg disabled:opacity-50 cursor-pointer"
          >
            <Send className="h-4 w-4" />
            Send
          </button>
        </div>
      </GlassCard>
    </div>
  );
}
