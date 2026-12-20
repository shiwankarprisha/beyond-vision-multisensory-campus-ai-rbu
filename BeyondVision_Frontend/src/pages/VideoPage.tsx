import React, { useEffect, useState } from "react";
import {
  Eye,
  Film,
  Image as ImageIcon,
  Layers,
  Loader2,
  MessageSquare,
  Play,
  Sparkles,
  Upload,
  Video,
  X,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiGet, apiPost, apiUpload, formatBytes, formatDuration } from "../lib/api";
import { Badge, GlassCard, LoadingPanel, SectionHeader, StatCard } from "../components/UI";

export function VideoPage() {
  const [overview, setOverview] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);
  const [activeTab, setActiveTab] = useState<"sports" | "lectures">("sports");

  // Upload & YOLO state
  const [uploading, setUploading] = useState(false);
  const [selectedUpload, setSelectedUpload] = useState<string>("");
  const [conf, setConf] = useState(0.4);
  const [intervalS, setIntervalS] = useState(2.0);
  const [enhanceMode, setEnhanceMode] = useState<"auto" | "always" | "off">("auto");
  const [claheEnabled, setClaheEnabled] = useState(true);
  const [deblurMild, setDeblurMild] = useState(false);
  const [frameViewMode, setFrameViewMode] = useState<"annotated" | "enhanced" | "original">("annotated");
  const [analyzing, setAnalyzing] = useState(false);
  const [activeAnalysis, setActiveAnalysis] = useState<any | null>(null);
  const [lightboxFrame, setLightboxFrame] = useState<any | null>(null);

  // Lecture tab state
  const [selectedLecture, setSelectedLecture] = useState<string>("Lecture_01");
  const [processingLecture, setProcessingLecture] = useState(false);
  const [lectureHumHz, setLectureHumHz] = useState<"auto" | 0 | 50 | 60>("auto");
  const [lectureDenoiseMode, setLectureDenoiseMode] = useState<"off" | "light" | "adaptive">("off");

  // Video Q&A
  const [qaQuestion, setQaQuestion] = useState("");
  const [qaLoading, setQaLoading] = useState(false);
  const [qaAnswer, setQaAnswer] = useState<any | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadOverview = async () => {
    const d = await apiGet<any>("/api/video/overview");
    setOverview(d);
    if (d.analyses?.length > 0 && !activeAnalysis) {
      setActiveAnalysis(d.analyses[0]);
    }
    if (d.uploaded_videos?.length > 0 && !selectedUpload) {
      setSelectedUpload(d.uploaded_videos[0].filename);
    }
  };

  useEffect(() => {
    loadOverview()
      .catch((e) => setErrorMsg(e.message))
      .finally(() => setLoading(false));
  }, []);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (![".mp4", ".avi", ".mov", ".jpg", ".jpeg", ".png"].includes(ext)) {
      setErrorMsg(`Unsupported media format '${ext}'. Please upload MP4, AVI, MOV, JPG, or PNG.`);
      e.target.value = "";
      return;
    }
    if (file.size > 100 * 1024 * 1024) {
      setErrorMsg("File exceeds the 100 MB upload limit.");
      e.target.value = "";
      return;
    }
    setUploading(true);
    setErrorMsg(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await apiUpload<any>("/api/video/upload", fd);
      setSelectedUpload(res.filename);
      await loadOverview();
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const handleRunYoloUpload = async () => {
    if (!selectedUpload) return;
    setAnalyzing(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<any>("/api/video/analyze-yolo", {
        filename: selectedUpload,
        conf,
        interval_s: intervalS,
        max_frames: 24,
        enhance_mode: enhanceMode,
        clahe: claheEnabled,
        sharpen_strength: 0.6,
        deblur_mild: deblurMild,
      });
      setActiveAnalysis(res);
      await loadOverview();
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setAnalyzing(false);
    }
  };

  const handleRunDatasetImage = async (relPath: string) => {
    setAnalyzing(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<any>("/api/video/analyze-dataset-image", {
        rel_path: relPath,
        conf,
        enhance_mode: enhanceMode,
        clahe: claheEnabled,
        sharpen_strength: 0.6,
        deblur_mild: deblurMild,
      });
      setActiveAnalysis(res);
      await loadOverview();
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setAnalyzing(false);
    }
  };

  const handleProcessLecture = async () => {
    if (!selectedUpload || !selectedUpload.toLowerCase().endsWith(".mp4")) {
      setErrorMsg("Please upload and select an .mp4 lecture video first.");
      return;
    }
    setProcessingLecture(true);
    setErrorMsg(null);
    try {
      await apiPost<any>("/api/video/process-lecture", {
        filename: selectedUpload,
        clean_audio: true,
        highpass_hz: 85,
        hum_freq_hz: lectureHumHz,
        denoise_mode: lectureDenoiseMode,
        vad_filter: true,
      });
      await loadOverview();
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setProcessingLecture(false);
    }
  };

  const handleAskVideo = async (qOverride?: string) => {
    const q = (qOverride ?? qaQuestion).trim();
    if (q.length < 3) {
      setErrorMsg("Please enter a video question of at least 3 characters.");
      return;
    }
    setQaLoading(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<any>("/api/video/ask", {
        question: q,
        lecture: activeTab === "lectures" ? selectedLecture : null,
        analysis_id: activeTab === "sports" && activeAnalysis ? activeAnalysis.analysis_id : null,
        k: 5,
      });
      setQaAnswer(res);
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setQaLoading(false);
    }
  };

  if (loading) return <LoadingPanel label="Loading Video Intelligence module..." />;
  if (!overview) return <GlassCard>Failed to load Video module.</GlassCard>;

  const finalMetrics = overview.yolo_metrics?.final_metrics || {};
  const lectureObj = overview.lectures?.find((l: any) => l.id === selectedLecture);

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Video Intelligence"
        subtitle="YOLOv11n sports object detection (best.pt) + MIT 6.0001 Lecture Video RAG & frame analysis."
        right={
          <div className="flex rounded-xl border border-[var(--border-glass)] bg-white/5 p-1">
            <button
              onClick={() => setActiveTab("sports")}
              className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition cursor-pointer ${
                activeTab === "sports"
                  ? "bg-blue-600 text-white"
                  : "text-[var(--text-secondary)]"
              }`}
            >
              Sports Detection (YOLOv11)
            </button>
            <button
              onClick={() => setActiveTab("lectures")}
              className={`rounded-lg px-3.5 py-1.5 text-xs font-semibold transition cursor-pointer ${
                activeTab === "lectures"
                  ? "bg-violet-600 text-white"
                  : "text-[var(--text-secondary)]"
              }`}
            >
              Lecture Video RAG ({overview.counts.processed_lectures})
            </button>
          </div>
        }
      />

      {errorMsg && (
        <div id="video-error">
          <GlassCard role="alert" className="border-rose-500/40 bg-rose-500/10 text-sm text-rose-300">
            {errorMsg}
          </GlassCard>
        </div>
      )}

      {/* KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="YOLO Dataset Images"
          value={overview.counts.yolo_dataset_images}
          sub="Classes: person, skateboard, sports_ball"
          icon={ImageIcon}
          accent="from-blue-500 to-indigo-600"
        />
        <StatCard
          label="YOLOv11n mAP@50"
          value={finalMetrics.mAP50 ? `${(finalMetrics.mAP50 * 100).toFixed(1)}%` : "—"}
          sub={`Precision ${(finalMetrics.precision * 100).toFixed(1)}% · Recall ${(finalMetrics.recall * 100).toFixed(1)}%`}
          icon={Eye}
          accent="from-cyan-500 to-blue-600"
        />
        <StatCard
          label="Processed Lectures"
          value={overview.counts.processed_lectures}
          sub="MIT 6.0001 Whisper + FAISS index"
          icon={Film}
          accent="from-violet-500 to-purple-600"
        />
        <StatCard
          label="Runtime Frames / Analyses"
          value={`${overview.counts.extracted_frames_runtime} / ${overview.counts.yolo_analyses_run}`}
          sub={`${overview.counts.uploaded_videos} uploaded media files`}
          icon={Layers}
          accent="from-emerald-500 to-teal-600"
        />
      </div>

      {activeTab === "sports" ? (
        <>
          {/* Upload + Video Preview + Dataset Test Gallery */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <GlassCard className="lg:col-span-5 space-y-4">
              <div>
                <h3 className="text-base font-bold text-[var(--text-primary)]">
                  Upload Video / Image for YOLOv11
                </h3>
                <p className="text-xs text-[var(--text-muted)]">
                  Accepts MP4, AVI, MOV, JPG, PNG. Extracts frames every {intervalS}s via OpenCV & detects with best.pt.
                </p>
              </div>

              <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-blue-500/40 bg-blue-500/5 p-5 text-center hover:bg-blue-500/10 transition">
                {uploading ? (
                  <Loader2 className="h-6 w-6 animate-spin text-blue-400" />
                ) : (
                  <Upload className="h-6 w-6 text-blue-400" />
                )}
                <span className="mt-2 text-xs font-semibold text-[var(--text-primary)]">
                  {uploading ? "Uploading..." : "Upload video or image"}
                </span>
                <span className="text-[11px] text-[var(--text-muted)]">
                  MP4, AVI, MOV, JPG, PNG
                </span>
                <input
                  type="file"
                  accept=".mp4,.avi,.mov,.jpg,.jpeg,.png"
                  className="hidden"
                  onChange={handleUpload}
                />
              </label>

              {overview.uploaded_videos?.length > 0 && (
                <div className="space-y-2 text-xs">
                  <label className="block text-[var(--text-muted)]">Uploaded Media</label>
                  <select
                    value={selectedUpload}
                    onChange={(e) => setSelectedUpload(e.target.value)}
                    className="w-full rounded-xl border border-[var(--border-glass)] bg-[var(--bg-secondary)] px-3 py-2"
                  >
                    {overview.uploaded_videos.map((u: any) => (
                      <option key={u.filename} value={u.filename}>
                        {u.filename} ({formatBytes(u.size_bytes)})
                      </option>
                    ))}
                  </select>

                  {selectedUpload && (
                    <div className="rounded-xl overflow-hidden border border-[var(--border-glass)] bg-black/30">
                      {selectedUpload.match(/\.(jpg|jpeg|png)$/i) ? (
                        <img
                          src={`/media/video_uploads/${selectedUpload}`}
                          alt={selectedUpload}
                          loading="lazy"
                          className="max-h-44 w-full object-contain"
                        />
                      ) : (
                        <video
                          src={`/media/video_uploads/${selectedUpload}`}
                          controls
                          className="max-h-44 w-full"
                        />
                      )}
                    </div>
                  )}
                </div>
              )}

              <div className="grid grid-cols-2 gap-3 text-xs">
                <label className="block">
                  <span className="text-[var(--text-muted)]">Confidence: {conf}</span>
                  <input
                    type="range"
                    min="0.1"
                    max="0.9"
                    step="0.05"
                    value={conf}
                    onChange={(e) => setConf(Number(e.target.value))}
                    className="w-full mt-1"
                  />
                </label>
                <label className="block">
                  <span className="text-[var(--text-muted)]">Frame Interval (s)</span>
                  <input
                    type="number"
                    min="0.5"
                    max="10"
                    step="0.5"
                    value={intervalS}
                    onChange={(e) => setIntervalS(Number(e.target.value))}
                    className="w-full mt-1 rounded-lg border border-[var(--border-glass)] bg-white/5 px-2.5 py-1"
                  />
                </label>
                <div>
                  <span className="block text-[var(--text-muted)] mb-1">Clarity Enhancement</span>
                  <select
                    value={enhanceMode}
                    onChange={(e) =>
                      setEnhanceMode(e.target.value as "auto" | "always" | "off")
                    }
                    className="w-full rounded-xl border border-[var(--border-glass)] bg-[var(--bg-secondary)] px-2.5 py-1.5 text-[var(--text-primary)]"
                  >
                    <option value="auto">Auto (Blurry / Dark Only)</option>
                    <option value="always">Always Enhance</option>
                    <option value="off">Off (Raw Frames)</option>
                  </select>
                </div>
                <div className="flex flex-col justify-end gap-1">
                  <label className="flex items-center gap-2 rounded-lg border border-[var(--border-glass)] bg-white/5 px-2.5 py-1 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={claheEnabled}
                      onChange={(e) => setClaheEnabled(e.target.checked)}
                    />
                    <span className="text-[var(--text-primary)]">LAB CLAHE</span>
                  </label>
                  <label className="flex items-center gap-2 rounded-lg border border-[var(--border-glass)] bg-white/5 px-2.5 py-1 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={deblurMild}
                      onChange={(e) => setDeblurMild(e.target.checked)}
                    />
                    <span className="text-[var(--text-primary)]">Mild Deblur</span>
                  </label>
                </div>
              </div>

              <button
                onClick={handleRunYoloUpload}
                disabled={analyzing || !selectedUpload}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-blue-600 to-indigo-600 px-4 py-2.5 text-xs font-semibold text-white disabled:opacity-50 cursor-pointer"
              >
                {analyzing ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                Extract Frames & Run YOLOv11
              </button>
            </GlassCard>

            {/* Dataset Test/Val Sample Runner */}
            <GlassCard className="lg:col-span-7 flex flex-col">
              <div className="flex items-center justify-between mb-3">
                <div>
                  <h3 className="text-base font-bold text-[var(--text-primary)]">
                    Roboflow Test & Val Sports Dataset Frames
                  </h3>
                  <p className="text-xs text-[var(--text-muted)]">
                    Click any existing dataset image to run live YOLOv11n inference (best.pt)
                  </p>
                </div>
                <Badge variant="blue">{overview.yolo_dataset.sample_images.length} images</Badge>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 max-h-[370px] overflow-y-auto pr-1">
                {overview.yolo_dataset.sample_images.map((img: any) => (
                  <div
                    key={img.rel_path}
                    className="group relative overflow-hidden rounded-xl border border-[var(--border-glass)] bg-black/25"
                  >
                    <img
                      src={img.url}
                      alt={`${img.split} sample frame ${img.name.split("_mp4")[0]}`}
                      loading="lazy"
                      className="h-28 w-full object-cover transition group-hover:scale-105"
                    />
                    <div className="p-2 flex items-center justify-between gap-1 text-[10px]">
                      <span className="truncate text-[var(--text-secondary)]">
                        {img.split}: {img.name.split("_mp4")[0]}
                      </span>
                      <button
                        onClick={() => handleRunDatasetImage(img.rel_path)}
                        disabled={analyzing}
                        className="rounded-md bg-blue-600/80 px-2 py-0.5 text-white hover:bg-blue-500 cursor-pointer shrink-0"
                      >
                        Detect
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </GlassCard>
          </div>

          {/* Active YOLO Detection Results + Extracted Frames Gallery */}
          {activeAnalysis && (
            <GlassCard glow className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-base font-bold text-[var(--text-primary)]">
                    Detection Results — {activeAnalysis.source}
                  </h3>
                  <p className="text-xs text-[var(--text-secondary)]">{activeAnalysis.summary}</p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  {activeAnalysis.enhancement_summary && (
                    <Badge variant="emerald">
                      Enhanced: {activeAnalysis.enhancement_summary.frames_enhanced}/
                      {activeAnalysis.enhancement_summary.frames_total}
                    </Badge>
                  )}
                  {Object.entries(activeAnalysis.class_counts || {}).map(([cls, cnt]: any) => (
                    <Badge key={cls} variant="cyan">
                      {cls}: {cnt}
                    </Badge>
                  ))}
                  <Badge variant="purple">Total: {activeAnalysis.total_detections}</Badge>
                </div>
              </div>

              {activeAnalysis.frames?.some((f: any) => f.original_url) && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-2 text-xs">
                  <span className="text-[var(--text-muted)]">
                    Frame View (click any frame for side-by-side Original vs Enhanced comparison)
                  </span>
                  <div className="flex rounded-lg border border-[var(--border-glass)] bg-black/20 p-0.5">
                    {(["annotated", "enhanced", "original"] as const).map((mode) => (
                      <button
                        key={mode}
                        type="button"
                        onClick={() => setFrameViewMode(mode)}
                        className={`rounded-md px-2.5 py-1 text-[11px] font-medium capitalize transition cursor-pointer ${
                          frameViewMode === mode
                            ? "bg-blue-600 text-white"
                            : "text-[var(--text-secondary)] hover:text-white"
                        }`}
                      >
                        {mode}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
                {(activeAnalysis.frames || []).map((fr: any) => {
                  const previewUrl =
                    frameViewMode === "original" && fr.original_url
                      ? fr.original_url
                      : frameViewMode === "enhanced" && fr.enhanced_url
                        ? fr.enhanced_url
                        : fr.annotated_url;
                  const qBefore = fr.quality_before;
                  const qAfter = fr.quality_after;
                  return (
                  <div
                    key={fr.frame_index}
                    onClick={() => setLightboxFrame(fr)}
                    className="cursor-pointer overflow-hidden rounded-xl border border-[var(--border-glass)] bg-black/30 hover:border-cyan-400/60 transition"
                  >
                    <img
                      src={previewUrl}
                      alt={`YOLOv11 detection frame ${fr.frame_index} at ${fr.timestamp}`}
                      loading="lazy"
                      className="h-40 w-full object-cover"
                    />
                    <div className="p-2.5 text-xs space-y-1">
                      <div className="flex items-center justify-between gap-1">
                        <span className="font-mono text-cyan-400">{fr.timestamp}</span>
                        <span className="text-[var(--text-muted)]">
                          {fr.detections.length} det(s)
                        </span>
                      </div>
                      {qBefore && (
                        <div className="flex items-center justify-between gap-1 text-[10px]">
                          <span className={fr.severe_blur_warning ? "text-amber-300 font-semibold" : "text-[var(--text-secondary)]"}>
                            {qBefore.quality_label} · Lap {qBefore.laplacian_var}
                            {fr.enhancement_applied && qAfter ? ` -> ${qAfter.laplacian_var}` : ""}
                          </span>
                          <span className={fr.enhancement_applied ? "text-emerald-300" : "text-[var(--text-muted)]"}>
                            {fr.enhancement_applied ? "Enhanced" : fr.skip_reason || "Raw"}
                          </span>
                        </div>
                      )}
                      <div className="flex flex-wrap gap-1">
                        {fr.detections.slice(0, 3).map((d: any, i: number) => (
                          <span
                            key={i}
                            className="rounded bg-white/10 px-1.5 py-0.5 text-[10px] text-[var(--text-primary)]"
                          >
                            {d.label} {(d.confidence * 100).toFixed(0)}%
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>
                  );
                })}
              </div>
            </GlassCard>
          )}

          {/* Training History Chart & Validation Artifacts */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <GlassCard className="lg:col-span-6">
              <h3 className="text-base font-bold text-[var(--text-primary)]">
                YOLOv11n Training Metrics (20 Epochs)
              </h3>
              <p className="text-xs text-[var(--text-muted)] mb-3">
                Parsed directly from runs/detect/BeyondVision/sports_detection/results.csv
              </p>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={overview.yolo_metrics?.history || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 1]} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "rgba(59,130,246,0.4)",
                        borderRadius: "12px",
                      }}
                    />
                    <Legend />
                    <Line type="monotone" dataKey="mAP50" stroke="#06b6d4" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="precision" stroke="#8b5cf6" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="recall" stroke="#10b981" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </GlassCard>

            <GlassCard className="lg:col-span-6">
              <h3 className="text-base font-bold text-[var(--text-primary)] mb-3">
                Saved Validation Plots
              </h3>
              <div className="grid grid-cols-2 gap-3 max-h-64 overflow-y-auto pr-1">
                {(overview.evaluation_artifacts || []).map((art: any) => (
                  <div
                    key={art.url}
                    onClick={() => setLightboxFrame({ annotated_url: art.url, timestamp: art.title, detections: [] })}
                    className="cursor-pointer overflow-hidden rounded-xl border border-[var(--border-glass)] bg-black/25 hover:border-blue-400/50"
                  >
                    <img
                      src={art.url}
                      alt={`YOLOv11n validation chart: ${art.title}`}
                      loading="lazy"
                      className="h-28 w-full object-cover"
                    />
                    <div className="p-2 text-[11px] font-medium text-[var(--text-secondary)]">
                      {art.title}
                    </div>
                  </div>
                ))}
              </div>
            </GlassCard>
          </div>
        </>
      ) : (
        /* MIT Lecture Video System Tab */
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <GlassCard className="lg:col-span-5 space-y-4">
            <h3 className="text-base font-bold text-[var(--text-primary)]">
              MIT 6.0001 Lecture Videos
            </h3>
            <div className="space-y-2">
              {(overview.lectures || []).map((lec: any) => (
                <button
                  key={lec.id}
                  onClick={() => setSelectedLecture(lec.id)}
                  className={`w-full rounded-xl border p-3 text-left transition cursor-pointer ${
                    selectedLecture === lec.id
                      ? "border-violet-400/60 bg-violet-500/10"
                      : "border-[var(--border-glass)] bg-white/5 hover:border-violet-400/35"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-semibold text-[var(--text-primary)]">
                      {lec.title}
                    </span>
                    <Badge variant="purple">{lec.chunk_count} chunks</Badge>
                  </div>
                  <div className="mt-1 text-xs text-[var(--text-muted)]">
                    Duration: {formatDuration(lec.duration_s)} · {lec.word_count.toLocaleString()} words
                  </div>
                </button>
              ))}
            </div>

            <div className="border-t border-[var(--border-glass)] pt-3 space-y-2">
              <div className="text-xs font-semibold text-[var(--text-primary)]">
                Index New Lecture Video (.mp4)
              </div>
              <input
                type="file"
                accept=".mp4"
                onChange={handleUpload}
                className="block w-full text-xs text-[var(--text-secondary)]"
              />
              <div className="grid grid-cols-2 gap-2 text-xs">
                <select
                  value={lectureHumHz}
                  onChange={(e) => {
                    const val = e.target.value;
                    setLectureHumHz(val === "auto" ? "auto" : (Number(val) as 0 | 50 | 60));
                  }}
                  className="rounded-xl border border-[var(--border-glass)] bg-[var(--bg-secondary)] px-2.5 py-1.5 text-[var(--text-primary)]"
                >
                  <option value="auto">Hum Notch: Auto</option>
                  <option value={50}>50 Hz Hum Notch</option>
                  <option value={60}>60 Hz Hum Notch</option>
                  <option value={0}>Hum Notch Off</option>
                </select>
                <select
                  value={lectureDenoiseMode}
                  onChange={(e) =>
                    setLectureDenoiseMode(e.target.value as "off" | "light" | "adaptive")
                  }
                  className="rounded-xl border border-[var(--border-glass)] bg-[var(--bg-secondary)] px-2.5 py-1.5 text-[var(--text-primary)]"
                >
                  <option value="off">Denoise: Off</option>
                  <option value="light">Denoise: Light</option>
                  <option value="adaptive">Denoise: Adaptive</option>
                </select>
              </div>
              <button
                onClick={handleProcessLecture}
                disabled={processingLecture || !selectedUpload}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-violet-600 px-4 py-2 text-xs font-semibold text-white disabled:opacity-50 cursor-pointer"
              >
                {processingLecture ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                Run Lecture Pipeline (Whisper + FAISS)
              </button>
            </div>
          </GlassCard>

          <GlassCard className="lg:col-span-7 space-y-4">
            <h3 className="text-base font-bold text-[var(--text-primary)]">
              {lectureObj?.title || selectedLecture} — Summary & Transcript
            </h3>
            {lectureObj?.summary_markdown ? (
              <div className="max-h-72 overflow-y-auto rounded-xl border border-[var(--border-glass)] bg-white/5 p-4 text-xs whitespace-pre-wrap leading-relaxed text-[var(--text-secondary)]">
                {lectureObj.summary_markdown}
              </div>
            ) : (
              <p className="text-xs text-[var(--text-muted)]">No summary markdown found.</p>
            )}
            <div className="max-h-56 overflow-y-auto space-y-1.5 pr-1">
              {(lectureObj?.transcript_segments || []).map((s: any, i: number) => (
                <div key={i} className="text-xs text-[var(--text-secondary)]">
                  <span className="font-mono text-violet-400">[{Math.floor(s.start)}s]</span> {s.text}
                </div>
              ))}
            </div>
          </GlassCard>
        </div>
      )}

      {/* Ask Your Video */}
      <GlassCard className="space-y-4">
        <div className="flex items-center gap-2">
          <MessageSquare className="h-5 w-5 text-blue-400" />
          <div>
            <h3 className="text-base font-bold text-[var(--text-primary)]">
              Ask Questions About Video ({activeTab === "sports" ? "YOLO Detections" : "Lecture Video FAISS"})
            </h3>
            <p className="text-xs text-[var(--text-muted)]">
              Grounded strictly in actual frame detections or lecture video transcript segments
            </p>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          {(activeTab === "sports"
            ? [
                "What objects are visible?",
                "Summarize the video detections.",
                "What happens across the extracted frames?",
              ]
            : [
                "What is a variable in Python?",
                "How does bisection search work?",
                "Explain strings and branching.",
              ]
          ).map((ex) => (
            <button
              key={ex}
              onClick={() => handleAskVideo(ex)}
              className="rounded-full border border-[var(--border-glass)] bg-white/5 px-3 py-1 text-xs text-[var(--text-secondary)] hover:border-blue-400/50 cursor-pointer"
            >
              {ex}
            </button>
          ))}
        </div>

        <div className="flex gap-2">
          <input
            aria-label="Video question"
            aria-invalid={Boolean(errorMsg)}
            aria-describedby={errorMsg ? "video-error" : undefined}
            value={qaQuestion}
            onChange={(e) => {
              setQaQuestion(e.target.value);
              if (errorMsg) setErrorMsg(null);
            }}
            onKeyDown={(e) => e.key === "Enter" && handleAskVideo()}
            placeholder="Ask a question about the video..."
            className="flex-1 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3.5 py-2.5 text-sm text-[var(--text-primary)] focus:outline-none"
          />
          <button
            onClick={() => handleAskVideo()}
            disabled={qaLoading || !qaQuestion.trim()}
            className="rounded-xl bg-blue-600 px-5 py-2.5 text-xs font-semibold text-white disabled:opacity-50 cursor-pointer"
          >
            {qaLoading ? "Searching..." : "Ask Video"}
          </button>
        </div>

        {qaAnswer && (
          <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-4 text-xs space-y-2 whitespace-pre-wrap">
            <div className="font-semibold text-blue-300">Mode: {qaAnswer.mode}</div>
            <div className="text-[var(--text-primary)] leading-relaxed">{qaAnswer.answer}</div>
          </div>
        )}
      </GlassCard>

      {/* Lightbox Modal for Enlarged Frames */}
      {lightboxFrame && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
          onClick={() => setLightboxFrame(null)}
        >
          <div
            className="relative max-w-5xl w-full rounded-2xl border border-[var(--border-glow)] bg-[var(--bg-secondary)] p-4 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm font-bold text-[var(--text-primary)]">
                  {lightboxFrame.timestamp}
                </span>
                {lightboxFrame.quality_before && (
                  <Badge variant={lightboxFrame.severe_blur_warning ? "amber" : "blue"}>
                    {lightboxFrame.quality_before.quality_label} (Lap {lightboxFrame.quality_before.laplacian_var}
                    {lightboxFrame.enhancement_applied && lightboxFrame.quality_after
                      ? ` -> ${lightboxFrame.quality_after.laplacian_var}`
                      : ""}
                    )
                  </Badge>
                )}
              </div>
              <button
                onClick={() => setLightboxFrame(null)}
                className="rounded-lg p-1 text-[var(--text-secondary)] hover:bg-white/10"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            {lightboxFrame.severe_blur_warning && (
              <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                Severe blur detected (`laplacian_var` &lt; 30). Enhancement improves local contrast only and cannot recover lost semantic fine detail.
              </div>
            )}

            {lightboxFrame.original_url && (lightboxFrame.enhanced_url || lightboxFrame.annotated_url) ? (
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                <div className="space-y-1">
                  <div className="text-[11px] font-semibold text-[var(--text-muted)]">
                    Original Decoded Frame (Re-encoded Preview)
                  </div>
                  <img
                    src={lightboxFrame.original_url}
                    alt="Original decoded frame"
                    className="max-h-[58vh] w-full object-contain rounded-xl bg-black"
                  />
                </div>
                <div className="space-y-1">
                  <div className="text-[11px] font-semibold text-cyan-300">
                    {lightboxFrame.enhancement_applied
                      ? `Enhanced (${(lightboxFrame.operations || []).join(", ")}) + YOLOv11`
                      : "Raw + YOLOv11"}
                  </div>
                  <img
                    src={lightboxFrame.annotated_url}
                    alt="Enhanced and detected frame"
                    className="max-h-[58vh] w-full object-contain rounded-xl bg-black"
                  />
                </div>
              </div>
            ) : (
              <img
                src={lightboxFrame.annotated_url}
                alt="Enlarged detection"
                className="max-h-[72vh] w-full object-contain rounded-xl bg-black"
              />
            )}

            {lightboxFrame.quality_before && (
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 text-[11px] rounded-xl border border-[var(--border-glass)] bg-white/5 p-2.5 text-[var(--text-secondary)]">
                <div>Laplacian: {lightboxFrame.quality_before.laplacian_var}{lightboxFrame.quality_after ? ` -> ${lightboxFrame.quality_after.laplacian_var}` : ""}</div>
                <div>Tenengrad: {lightboxFrame.quality_before.tenengrad}{lightboxFrame.quality_after ? ` -> ${lightboxFrame.quality_after.tenengrad}` : ""}</div>
                <div>Brightness L: {lightboxFrame.quality_before.brightness_mean}{lightboxFrame.quality_after ? ` -> ${lightboxFrame.quality_after.brightness_mean}` : ""}</div>
                <div>Contrast std: {lightboxFrame.quality_before.contrast_std}{lightboxFrame.quality_after ? ` -> ${lightboxFrame.quality_after.contrast_std}` : ""}</div>
              </div>
            )}

            {lightboxFrame.detections?.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {lightboxFrame.detections.map((d: any, i: number) => (
                  <Badge key={i} variant="cyan">
                    {d.label}: {(d.confidence * 100).toFixed(1)}%
                  </Badge>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
