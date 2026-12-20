import React, { useEffect, useMemo, useState } from "react";
import {
  AudioLines,
  Check,
  Copy,
  Download,
  FileAudio,
  Loader2,
  MessageSquare,
  Play,
  Search,
  Sparkles,
  Upload,
} from "lucide-react";
import { apiGet, apiPost, apiUpload, fmtTimestamp, formatBytes, formatDuration } from "../lib/api";
import { Badge, GlassCard, LoadingPanel, SectionHeader, StatCard } from "../components/UI";

const EXAMPLE_QUESTIONS = [
  "What is the main topic of this recording?",
  "Summarize the important points.",
  "What advice or key statements were shared?",
  "What did the speaker say about communication or cyber bullying?",
];

export function AudioPage() {
  const [overview, setOverview] = useState<any | null>(null);
  const [selectedId, setSelectedId] = useState<string>("");
  const [detail, setDetail] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);

  // Upload & process state
  const [uploading, setUploading] = useState(false);
  const [uploadedInfo, setUploadedInfo] = useState<any | null>(null);
  const [processing, setProcessing] = useState(false);
  const [whisperModel, setWhisperModel] = useState("small");
  const [highpassHz, setHighpassHz] = useState<number>(85);
  const [humFreqHz, setHumFreqHz] = useState<"auto" | 0 | 50 | 60>("auto");
  const [denoiseMode, setDenoiseMode] = useState<"off" | "light" | "adaptive">("off");
  const [vadFilter, setVadFilter] = useState<boolean>(true);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Transcript UI
  const [transcriptQuery, setTranscriptQuery] = useState("");
  const [copied, setCopied] = useState(false);

  // Ask Your Audio
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [qaHistory, setQaHistory] = useState<any[]>([]);

  // WER Evaluation
  const [werStart, setWerStart] = useState(0);
  const [werEnd, setWerEnd] = useState(90);
  const [customRef, setCustomRef] = useState("");
  const [werLoading, setWerLoading] = useState(false);
  const [werLiveResult, setWerLiveResult] = useState<any | null>(null);

  const loadOverview = async (keepSelection?: string) => {
    const d = await apiGet<any>("/api/audio/overview");
    setOverview(d);
    const target = keepSelection || selectedId || d.recordings?.[0]?.id || "";
    if (target) {
      setSelectedId(target);
      const det = await apiGet<any>(`/api/audio/recordings/${encodeURIComponent(target)}`);
      setDetail(det);
      setCustomRef(det.reference_text || "");
    }
  };

  useEffect(() => {
    loadOverview()
      .catch((e) => setErrorMsg(e.message))
      .finally(() => setLoading(false));
  }, []);

  const handleSelectRecording = async (id: string) => {
    setSelectedId(id);
    setWerLiveResult(null);
    setErrorMsg(null);
    try {
      const det = await apiGet<any>(`/api/audio/recordings/${encodeURIComponent(id)}`);
      setDetail(det);
      setCustomRef(det.reference_text || "");
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (![".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"].includes(ext)) {
      setErrorMsg(`Unsupported audio format '${ext}'. Allowed: WAV, MP3, M4A, FLAC, OGG, AAC.`);
      e.target.value = "";
      return;
    }
    if (file.size > 100 * 1024 * 1024) {
      setErrorMsg("Audio file exceeds the 100 MB upload limit.");
      e.target.value = "";
      return;
    }
    setUploading(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await apiUpload<any>("/api/audio/upload", fd);
      setUploadedInfo(res);
      setStatusMsg(`Uploaded ${res.filename} (${formatBytes(res.size_bytes)}). Ready to run pipeline.`);
      await loadOverview(res.id);
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const handleProcess = async (steps: string[]) => {
    if (!selectedId) return;
    setProcessing(true);
    setErrorMsg(null);
    setStatusMsg(
      `Running [${steps.join(", ")}] on ${selectedId} (Whisper '${whisperModel}' int8, hum=${humFreqHz === "auto" ? "Auto" : humFreqHz ? `${humFreqHz}Hz` : "Off"}, denoise=${denoiseMode})...`
    );
    try {
      await apiPost<any>("/api/audio/process", {
        stem: selectedId,
        model_name: whisperModel,
        denoise: denoiseMode !== "off",
        highpass_hz: highpassHz,
        hum_freq_hz: humFreqHz,
        denoise_mode: denoiseMode,
        vad_filter: vadFilter,
        steps,
        force: true,
      });
      setStatusMsg(`Completed [${steps.join(", ")}] for ${selectedId}.`);
      await loadOverview(selectedId);
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setProcessing(false);
    }
  };

  const handleAsk = async (qOverride?: string) => {
    const q = (qOverride ?? question).trim();
    if (!selectedId) return;
    if (q.length < 3) {
      setErrorMsg("Please enter a recording question of at least 3 characters.");
      return;
    }
    setAsking(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<any>("/api/audio/ask", { stem: selectedId, question: q, top_k: 4 });
      setQaHistory((prev) => [{ question: q, ...res }, ...prev]);
      if (!qOverride) setQuestion("");
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setAsking(false);
    }
  };

  const handleRunWer = async () => {
    if (!selectedId) return;
    if (werStart < 0 || werEnd <= werStart) {
      setErrorMsg("WER evaluation window requires End (s) to be greater than Start (s), with Start >= 0.");
      return;
    }
    setWerLoading(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<any>("/api/audio/evaluate-wer", {
        stem: selectedId,
        reference_text: customRef.trim() ? customRef : null,
        start: werStart,
        end: werEnd,
      });
      setWerLiveResult(res);
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setWerLoading(false);
    }
  };

  const segments = detail?.transcript?.segments || [];
  const filteredSegments = useMemo(() => {
    const q = transcriptQuery.trim().toLowerCase();
    if (!q) return segments;
    return segments.filter((s: any) => s.text.toLowerCase().includes(q));
  }, [segments, transcriptQuery]);

  const handleCopyTranscript = () => {
    const text = segments.map((s: any) => `[${fmtTimestamp(s.start)}] ${s.text}`).join("\n");
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  if (loading) return <LoadingPanel label="Loading Audio Intelligence module..." />;
  if (!overview) return <GlassCard>Failed to load Audio module.</GlassCard>;

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Audio Intelligence"
        subtitle="16 kHz audio standardization, OpenAI Whisper ASR, topic summarization, timestamped Q&A, and WER evaluation."
        right={
          <div className="flex flex-wrap gap-2">
            <Badge variant="cyan">
              {overview.models.faster_whisper_installed ? "Faster-Whisper (int8)" : "Whisper"}: {whisperModel}
            </Badge>
            <Badge variant={overview.models.ffmpeg_available ? "emerald" : "amber"}>
              FFmpeg: {overview.models.ffmpeg_available ? "Available" : "Missing"}
            </Badge>
          </div>
        }
      />

      {errorMsg && (
        <div id="audio-error">
          <GlassCard role="alert" className="border-rose-500/40 bg-rose-500/10 text-sm text-rose-300">
            {errorMsg}
          </GlassCard>
        </div>
      )}
      {statusMsg && (
        <GlassCard className="border-cyan-500/40 bg-cyan-500/10 text-sm text-cyan-200">
          {statusMsg}
        </GlassCard>
      )}

      {/* KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Total Audio Files"
          value={overview.counts.total_audio_files}
          sub={`${overview.counts.raw_audio_files} raw + ${overview.counts.processed_audio_files} standardized`}
          icon={FileAudio}
          accent="from-cyan-500 to-blue-600"
        />
        <StatCard
          label="Available Transcripts"
          value={overview.counts.transcripts}
          sub="Timestamped Whisper JSON & TXT"
          icon={AudioLines}
          accent="from-indigo-500 to-violet-600"
        />
        <StatCard
          label="Generated Summaries"
          value={overview.counts.summaries}
          sub="5-minute topic windows + key points"
          icon={Sparkles}
          accent="from-purple-500 to-fuchsia-600"
        />
        <StatCard
          label="Recorded WER"
          value="0.0% – 1.7%"
          sub="Interview (1.7%) · Presentation (0.0%)"
          icon={Check}
          accent="from-emerald-500 to-teal-600"
        />
      </div>

      {/* Recording Selector + Upload & Pipeline Controls */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <GlassCard className="lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
            <div>
              <h3 className="text-base font-bold text-[var(--text-primary)]">
                Audio Dataset & Processed Recordings
              </h3>
              <p className="text-xs text-[var(--text-muted)]">
                Select any recording to inspect its transcript, summary, Q&A, or WER evaluation
              </p>
            </div>
          </div>

          <div className="space-y-2.5 max-h-80 overflow-y-auto pr-1">
            {overview.recordings.map((rec: any) => {
              const active = rec.id === selectedId;
              return (
                <button
                  key={rec.id}
                  onClick={() => handleSelectRecording(rec.id)}
                  className={`w-full rounded-xl border p-3 text-left transition cursor-pointer ${
                    active
                      ? "border-cyan-400/60 bg-cyan-500/10"
                      : "border-[var(--border-glass)] bg-white/5 hover:border-violet-400/40"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <FileAudio className="h-4 w-4 text-cyan-400" />
                      <span className="text-sm font-semibold text-[var(--text-primary)]">
                        {rec.filename}
                      </span>
                      <Badge variant="neutral">{rec.category}</Badge>
                    </div>
                    <div className="flex items-center gap-1.5">
                      {rec.preprocessed && <Badge variant="blue">16kHz</Badge>}
                      {rec.has_transcript && <Badge variant="cyan">Transcript</Badge>}
                      {rec.has_summary && <Badge variant="purple">Summary</Badge>}
                      {rec.has_reference && <Badge variant="emerald">WER Ref</Badge>}
                    </div>
                  </div>
                  <div className="mt-1.5 flex flex-wrap gap-4 text-xs text-[var(--text-muted)]">
                    <span>Size: {formatBytes(rec.raw_size_bytes)}</span>
                    <span>Duration: {formatDuration(rec.duration_s)}</span>
                    {rec.word_count && <span>Words: {rec.word_count.toLocaleString()}</span>}
                    {rec.language && <span>Lang: {rec.language}</span>}
                  </div>
                </button>
              );
            })}
          </div>
        </GlassCard>

        <GlassCard className="lg:col-span-5 space-y-4">
          <div>
            <h3 className="text-base font-bold text-[var(--text-primary)]">
              Upload & Process Audio
            </h3>
            <p className="text-xs text-[var(--text-muted)]">
              Supports WAV, MP3, M4A, FLAC, OGG, AAC via audio_pipeline.py
            </p>
          </div>

          <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-cyan-500/40 bg-cyan-500/5 p-5 text-center hover:bg-cyan-500/10 transition">
            {uploading ? (
              <Loader2 className="h-6 w-6 animate-spin text-cyan-400" />
            ) : (
              <Upload className="h-6 w-6 text-cyan-400" />
            )}
            <span className="mt-2 text-xs font-semibold text-[var(--text-primary)]">
              {uploading ? "Uploading audio..." : "Click to upload audio file"}
            </span>
            <span className="mt-0.5 text-[11px] text-[var(--text-muted)]">
              WAV, MP3, M4A, FLAC
            </span>
            <input
              type="file"
              accept=".wav,.mp3,.m4a,.flac,.ogg,.aac"
              className="hidden"
              onChange={handleUpload}
            />
          </label>

          {uploadedInfo && (
            <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-2.5 text-xs">
              <div className="font-semibold text-[var(--text-primary)]">
                Uploaded: {uploadedInfo.filename}
              </div>
              <div className="text-[var(--text-muted)]">
                {formatBytes(uploadedInfo.size_bytes)}
                {uploadedInfo.duration_s ? ` · ${formatDuration(uploadedInfo.duration_s)}` : ""}
              </div>
            </div>
          )}

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="block text-[var(--text-muted)] mb-1">Whisper Model</label>
              <select
                value={whisperModel}
                onChange={(e) => setWhisperModel(e.target.value)}
                className="w-full rounded-xl border border-[var(--border-glass)] bg-[var(--bg-secondary)] px-3 py-2 text-[var(--text-primary)]"
              >
                <option value="tiny">tiny (fastest)</option>
                <option value="base">base</option>
                <option value="small">small (default)</option>
                <option value="medium">medium</option>
              </select>
            </div>
            <div>
              <label className="block text-[var(--text-muted)] mb-1">Buzz / Hum Notch</label>
              <select
                value={humFreqHz}
                onChange={(e) => {
                  const val = e.target.value;
                  setHumFreqHz(val === "auto" ? "auto" : (Number(val) as 0 | 50 | 60));
                }}
                className="w-full rounded-xl border border-[var(--border-glass)] bg-[var(--bg-secondary)] px-3 py-2 text-[var(--text-primary)]"
              >
                <option value="auto">Auto (Conservative 50/60 Hz)</option>
                <option value={50}>50 Hz (Manual India)</option>
                <option value={60}>60 Hz (Manual US / NTSC)</option>
                <option value={0}>Off</option>
              </select>
            </div>
            <div>
              <label className="block text-[var(--text-muted)] mb-1">Noise Reduction</label>
              <select
                value={denoiseMode}
                onChange={(e) =>
                  setDenoiseMode(e.target.value as "off" | "light" | "adaptive")
                }
                className="w-full rounded-xl border border-[var(--border-glass)] bg-[var(--bg-secondary)] px-3 py-2 text-[var(--text-primary)]"
              >
                <option value="off">Off (Preserve Natural)</option>
                <option value="light">Light (Stationary Hum)</option>
                <option value="adaptive">Adaptive (Campus Noise)</option>
              </select>
            </div>
            <div className="flex flex-col justify-end gap-1.5">
              <label className="flex items-center gap-2 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-1.5 w-full cursor-pointer">
                <input
                  type="checkbox"
                  checked={highpassHz > 0}
                  onChange={(e) => setHighpassHz(e.target.checked ? 85 : 0)}
                />
                <span className="text-[var(--text-primary)]">High-Pass (85 Hz)</span>
              </label>
              <label className="flex items-center gap-2 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-1.5 w-full cursor-pointer">
                <input
                  type="checkbox"
                  checked={vadFilter}
                  onChange={(e) => setVadFilter(e.target.checked)}
                />
                <span className="text-[var(--text-primary)]">Silero VAD</span>
              </label>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <button
              disabled={processing || !selectedId}
              onClick={() => handleProcess(["preprocess", "transcribe", "summarize"])}
              className="col-span-2 inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-600 to-indigo-600 px-4 py-2.5 text-xs font-semibold text-white hover:brightness-110 disabled:opacity-50 cursor-pointer"
            >
              {processing ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              Run Full Pipeline on "{selectedId}"
            </button>
            <button
              disabled={processing || !selectedId}
              onClick={() => handleProcess(["preprocess"])}
              className="rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-2 text-xs font-medium hover:bg-white/10 disabled:opacity-50 cursor-pointer"
            >
              Preprocess Only
            </button>
            <button
              disabled={processing || !selectedId}
              onClick={() => handleProcess(["summarize"])}
              className="rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-2 text-xs font-medium hover:bg-white/10 disabled:opacity-50 cursor-pointer"
            >
              Regenerate Summary
            </button>
          </div>
        </GlassCard>
      </div>

      {/* Original vs Preprocessed Audio A/B Comparison */}
      {detail && (detail.raw_media_url || detail.processed_media_url) && (
        <GlassCard className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-[var(--text-primary)]">
                Original vs Preprocessed Audio Comparison — {detail.recording.id}
              </h3>
              <p className="text-xs text-[var(--text-muted)]">
                Compare the unmodified original recording against the standardized 16 kHz cleaned track
              </p>
            </div>
            {detail.preprocess_info?.filters_applied?.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {detail.preprocess_info.hum_detected_hz ? (
                  <Badge variant="amber">
                    Detected {detail.preprocess_info.hum_detected_hz} Hz Hum
                  </Badge>
                ) : detail.preprocess_info.hum_freq_hz === "auto" ? (
                  <Badge variant="emerald">Auto Hum: Clean</Badge>
                ) : null}
                {detail.preprocess_info.filters_applied.map((f: string) => (
                  <Badge key={f} variant="cyan">{f}</Badge>
                ))}
              </div>
            )}
          </div>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[var(--text-primary)]">Original Input Audio</span>
                {detail.preprocess_info?.rms_db_before !== undefined && (
                  <span className="text-[11px] text-[var(--text-muted)]">
                    RMS {detail.preprocess_info.rms_db_before} dBFS · {detail.preprocess_info.duration_before_s}s
                  </span>
                )}
              </div>
              {detail.raw_media_url ? (
                <audio controls preload="metadata" src={detail.raw_media_url} className="w-full h-9" />
              ) : (
                <div className="text-xs text-[var(--text-muted)]">Original raw file not available.</div>
              )}
            </div>
            <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/5 p-3 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-cyan-200">Processed 16 kHz WAV</span>
                {detail.preprocess_info?.rms_db_after !== undefined && (
                  <span className="text-[11px] text-[var(--text-muted)]">
                    RMS {detail.preprocess_info.rms_db_after} dBFS · {detail.preprocess_info.duration_after_s}s
                  </span>
                )}
              </div>
              {detail.processed_media_url ? (
                <audio controls preload="metadata" src={detail.processed_media_url} className="w-full h-9" />
              ) : (
                <div className="text-xs text-[var(--text-muted)]">
                  Run Preprocess or Full Pipeline to generate cleaned 16 kHz audio.
                </div>
              )}
            </div>
          </div>
        </GlassCard>
      )}

      {/* Transcript + Summary */}
      {detail && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <GlassCard className="lg:col-span-7 flex flex-col">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
              <div>
                <h3 className="text-base font-bold text-[var(--text-primary)]">
                  Timestamped Transcript — {detail.recording.id}
                </h3>
                <p className="text-xs text-[var(--text-muted)]">
                  {segments.length} segments · Note: Speaker diarization is not supported by audio_pipeline.py
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={handleCopyTranscript}
                  disabled={!segments.length}
                  className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-glass)] bg-white/5 px-2.5 py-1.5 text-xs hover:bg-white/10 cursor-pointer"
                >
                  {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
                  {copied ? "Copied" : "Copy"}
                </button>
                <a
                  href={`/api/audio/export/${encodeURIComponent(detail.recording.id)}?fmt=txt`}
                  className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-glass)] bg-white/5 px-2.5 py-1.5 text-xs hover:bg-white/10"
                >
                  <Download className="h-3.5 w-3.5" /> TXT
                </a>
                <a
                  href={`/api/audio/export/${encodeURIComponent(detail.recording.id)}?fmt=json`}
                  className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-glass)] bg-white/5 px-2.5 py-1.5 text-xs hover:bg-white/10"
                >
                  <Download className="h-3.5 w-3.5" /> JSON
                </a>
              </div>
            </div>

            <div className="relative mb-3">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
              <input
                value={transcriptQuery}
                onChange={(e) => setTranscriptQuery(e.target.value)}
                placeholder="Search inside transcript..."
                className="w-full rounded-xl border border-[var(--border-glass)] bg-white/5 pl-9 pr-3 py-2 text-xs text-[var(--text-primary)] focus:border-cyan-400/50 focus:outline-none"
              />
            </div>

            <div className="max-h-96 space-y-2 overflow-y-auto pr-1">
              {filteredSegments.length === 0 ? (
                <p className="text-xs text-[var(--text-muted)] py-6 text-center">
                  No transcript segments match or recording has not been transcribed yet.
                </p>
              ) : (
                filteredSegments.map((s: any, idx: number) => (
                  <div
                    key={idx}
                    className="flex gap-3 rounded-xl border border-[var(--border-glass)] bg-white/5 p-2.5 text-xs"
                  >
                    <span className="font-mono text-[11px] font-semibold text-cyan-400 shrink-0">
                      [{fmtTimestamp(s.start)} – {fmtTimestamp(s.end)}]
                    </span>
                    <span className="text-[var(--text-primary)] leading-relaxed">{s.text}</span>
                  </div>
                ))
              )}
            </div>
          </GlassCard>

          <GlassCard className="lg:col-span-5 flex flex-col">
            <h3 className="text-base font-bold text-[var(--text-primary)] mb-1">
              Audio Summary & Topics
            </h3>
            <p className="text-xs text-[var(--text-muted)] mb-3">
              TF-IDF extracted topics and key statements across 5-minute windows
            </p>

            {!detail.summary ? (
              <p className="text-xs text-[var(--text-muted)]">No summary generated yet.</p>
            ) : (
              <div className="space-y-4 max-h-[420px] overflow-y-auto pr-1">
                <div>
                  <div className="text-xs font-semibold text-[var(--text-secondary)] mb-1.5">
                    Main Topics
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {(detail.summary.main_topics || []).map((t: string) => (
                      <Badge key={t} variant="purple">
                        {t}
                      </Badge>
                    ))}
                  </div>
                </div>

                {detail.summary.llm_summary && (
                  <div className="rounded-xl border border-violet-500/30 bg-violet-500/10 p-3 text-xs whitespace-pre-wrap">
                    {detail.summary.llm_summary}
                  </div>
                )}

                <div className="space-y-2.5">
                  {(detail.summary.sections || []).map((sec: any, idx: number) => (
                    <div
                      key={idx}
                      className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 text-xs"
                    >
                      <div className="flex items-center justify-between gap-2 mb-1.5">
                        <span className="font-mono font-semibold text-cyan-400">
                          {sec.time}
                        </span>
                        <span className="text-[11px] text-[var(--text-muted)]">
                          {(sec.topics || []).slice(0, 4).join(", ")}
                        </span>
                      </div>
                      <ul className="list-disc pl-4 space-y-1 text-[var(--text-secondary)]">
                        {(sec.key_points || []).map((kp: string, kIdx: number) => (
                          <li key={kIdx}>{kp}</li>
                        ))}
                      </ul>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </GlassCard>
        </div>
      )}

      {/* Ask Your Audio + WER Evaluation */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <GlassCard className="lg:col-span-6 space-y-4">
          <div className="flex items-center gap-2">
            <MessageSquare className="h-5 w-5 text-cyan-400" />
            <div>
              <h3 className="text-base font-bold text-[var(--text-primary)]">
                Ask Your Audio
              </h3>
              <p className="text-xs text-[var(--text-muted)]">
                Semantic (all-MiniLM-L6-v2) + TF-IDF retrieval with timestamp citations
              </p>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {EXAMPLE_QUESTIONS.map((eq) => (
              <button
                key={eq}
                onClick={() => handleAsk(eq)}
                className="rounded-full border border-[var(--border-glass)] bg-white/5 px-3 py-1 text-[11px] text-[var(--text-secondary)] hover:border-cyan-400/50 hover:text-[var(--text-primary)] cursor-pointer"
              >
                {eq}
              </button>
            ))}
          </div>

          <div className="flex gap-2">
            <input
              aria-label="Recording question"
              aria-invalid={Boolean(errorMsg)}
              aria-describedby={errorMsg ? "audio-error" : undefined}
              value={question}
              onChange={(e) => {
                setQuestion(e.target.value);
                if (errorMsg) setErrorMsg(null);
              }}
              onKeyDown={(e) => e.key === "Enter" && handleAsk()}
              placeholder={`Ask about ${selectedId}...`}
              className="flex-1 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3.5 py-2.5 text-sm text-[var(--text-primary)] focus:border-cyan-400/50 focus:outline-none"
            />
            <button
              onClick={() => handleAsk()}
              disabled={asking || !question.trim()}
              className="rounded-xl bg-gradient-to-r from-cyan-600 to-blue-600 px-4 py-2.5 text-xs font-semibold text-white disabled:opacity-50 cursor-pointer"
            >
              {asking ? "Thinking..." : "Ask"}
            </button>
          </div>

          <div className="space-y-3 max-h-72 overflow-y-auto pr-1">
            {qaHistory.map((item, idx) => (
              <div
                key={idx}
                className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 text-xs space-y-2"
              >
                <div className="font-semibold text-cyan-300">Q: {item.question}</div>
                <div className="whitespace-pre-wrap text-[var(--text-primary)] leading-relaxed">
                  {item.answer}
                </div>
                {item.sources?.length > 0 && (
                  <div className="space-y-1 pt-1 border-t border-[var(--border-glass)]">
                    {item.sources.map((src: any, sIdx: number) => (
                      <div key={sIdx} className="text-[11px] text-[var(--text-muted)]">
                        <span className="font-mono text-cyan-400">[{src.time}]</span> (score {src.score}) —{" "}
                        {src.text}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </GlassCard>

        <GlassCard className="lg:col-span-6 space-y-4">
          <div>
            <h3 className="text-base font-bold text-[var(--text-primary)]">
              Speech Recognition Evaluation (WER)
            </h3>
            <p className="text-xs text-[var(--text-muted)]">
              Actual results from results/wer_results.txt + live evaluate_wer.py runner (CER is not implemented)
            </p>
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {(overview.wer_evaluations || []).map((w: any) => (
              <div
                key={w.id}
                className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs"
              >
                <div className="flex items-center justify-between">
                  <span className="font-bold text-[var(--text-primary)]">{w.id}</span>
                  <Badge variant="emerald">WER {w.wer_percent}%</Badge>
                </div>
                <div className="mt-1.5 text-[11px] text-[var(--text-secondary)]">
                  Window: {w.window} · Ref words: {w.ref_words} · S={w.substitutions}, D={w.deletions}, I={w.insertions}
                </div>
              </div>
            ))}
          </div>

          <div className="space-y-2.5 border-t border-[var(--border-glass)] pt-3">
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <label className="flex items-center gap-1.5">
                Start (s):
                <input
                  type="number"
                  value={werStart}
                  onChange={(e) => setWerStart(Number(e.target.value))}
                  className="w-20 rounded-lg border border-[var(--border-glass)] bg-white/5 px-2 py-1"
                />
              </label>
              <label className="flex items-center gap-1.5">
                End (s):
                <input
                  type="number"
                  value={werEnd}
                  onChange={(e) => setWerEnd(Number(e.target.value))}
                  className="w-20 rounded-lg border border-[var(--border-glass)] bg-white/5 px-2 py-1"
                />
              </label>
              <button
                onClick={handleRunWer}
                disabled={werLoading}
                className="ml-auto rounded-xl bg-violet-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-violet-500 cursor-pointer"
              >
                {werLoading ? "Evaluating..." : "Compute WER"}
              </button>
            </div>

            <textarea
              value={customRef}
              onChange={(e) => setCustomRef(e.target.value)}
              rows={3}
              placeholder="Reference transcript text (auto-loaded from refs/ if available)..."
              className="w-full rounded-xl border border-[var(--border-glass)] bg-white/5 p-2.5 text-xs text-[var(--text-primary)] focus:outline-none"
            />

            {werLiveResult && (
              <div className="rounded-xl border border-violet-500/35 bg-violet-500/10 p-3 text-xs space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-bold text-[var(--text-primary)]">
                    WER = {werLiveResult.wer_percent}% (~{werLiveResult.accuracy_percent}% word accuracy)
                  </span>
                  <span className="text-[11px] text-[var(--text-secondary)]">
                    Ref={werLiveResult.ref_words} | Hyp={werLiveResult.hyp_words} | S={werLiveResult.substitutions} D={werLiveResult.deletions} I={werLiveResult.insertions}
                  </span>
                </div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 text-[11px]">
                  <div className="rounded-lg bg-black/20 p-2 max-h-24 overflow-y-auto">
                    <div className="font-semibold text-emerald-300 mb-0.5">Reference</div>
                    {werLiveResult.reference_text}
                  </div>
                  <div className="rounded-lg bg-black/20 p-2 max-h-24 overflow-y-auto">
                    <div className="font-semibold text-cyan-300 mb-0.5">Predicted (Whisper)</div>
                    {werLiveResult.predicted_text}
                  </div>
                </div>
              </div>
            )}
          </div>
        </GlassCard>
      </div>
    </div>
  );
}
