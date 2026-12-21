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
  const [modelType, setModelType] = useState<"sports" | "ppe">("sports");
  const [includeOshaGuidance, setIncludeOshaGuidance] = useState(true);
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

  const handleSelectModelType = (next: "sports" | "ppe") => {
    setModelType(next);
    if (next === "ppe") {
      setConf(0.25);
      setEnhanceMode("off");
    } else {
      setConf(0.4);
      setEnhanceMode("auto");
    }
  };

  const handleRunYoloUpload = async () => {
    if (!selectedUpload) return;
    setAnalyzing(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<any>("/api/video/analyze-yolo", {
        filename: selectedUpload,
        model_type: modelType,
        conf,
        interval_s: intervalS,
        max_frames: 24,
        enhance_mode: enhanceMode,
        clahe: claheEnabled,
        sharpen_strength: 0.6,
        deblur_mild: deblurMild,
        include_osha_guidance: modelType === "ppe" ? includeOshaGuidance : false,
      });
      setActiveAnalysis(res);
      await loadOverview();
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setAnalyzing(false);
    }
  };

  const handleRunDatasetImage = async (relPath: string, overrideModelType?: "sports" | "ppe") => {
    const targetModel = overrideModelType || modelType;
    setAnalyzing(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<any>("/api/video/analyze-dataset-image", {
        rel_path: relPath,
        model_type: targetModel,
        conf,
        enhance_mode: enhanceMode,
        clahe: claheEnabled,
        sharpen_strength: 0.6,
        deblur_mild: deblurMild,
        include_osha_guidance: targetModel === "ppe" ? includeOshaGuidance : false,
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

  const activeYoloMetrics = modelType === "ppe" ? overview.ppe_metrics : overview.yolo_metrics;
  const finalMetrics = activeYoloMetrics?.final_metrics || {};
  const activeEvalArtifacts =
    modelType === "ppe" ? overview.ppe_evaluation_artifacts || [] : overview.evaluation_artifacts || [];
  const lectureObj = overview.lectures?.find((l: any) => l.id === selectedLecture);

  return (
    <div className="space-y-6 min-w-0">
      <SectionHeader
        title="Video Intelligence"
        subtitle="YOLOv11n Sports & Lab PPE detection + MIT 6.0001 Lecture Video RAG & frame analysis."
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
              Sports &amp; PPE Detection (YOLOv11)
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
          label={modelType === "ppe" ? "PPE Eval Dataset Images" : "YOLO Dataset Images"}
          value={
            modelType === "ppe"
              ? overview.counts.ppe_eval_images ?? 0
              : overview.counts.yolo_dataset_images
          }
          sub={
            modelType === "ppe"
              ? "Sequence-disjoint Valid (019) & Test (001)"
              : "Classes: person, skateboard, sports_ball"
          }
          icon={ImageIcon}
          accent="from-blue-500 to-indigo-600"
        />
        <StatCard
          label={modelType === "ppe" ? "PPE Epoch 15 mAP@50" : "YOLOv11n mAP@50"}
          value={finalMetrics.mAP50 ? `${(finalMetrics.mAP50 * 100).toFixed(1)}%` : "—"}
          sub={
            finalMetrics.precision !== undefined
              ? `Precision ${(finalMetrics.precision * 100).toFixed(1)}% · Recall ${(finalMetrics.recall * 100).toFixed(1)}%`
              : "Experimental checkpoint"
          }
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
                  Accepts MP4, AVI, MOV, JPG, PNG. Extracts frames every {intervalS}s via OpenCV &amp; detects with{" "}
                  {modelType === "ppe" ? "PPE Epoch 15 best.pt (raw default)" : "Sports best.pt"}.
                </p>
              </div>

              <div className="space-y-1.5 text-xs">
                <span className="block font-semibold text-[var(--text-secondary)]">Detection Model</span>
                <div className="grid grid-cols-2 gap-2 rounded-xl border border-[var(--border-glass)] bg-white/5 p-1">
                  <button
                    type="button"
                    onClick={() => handleSelectModelType("sports")}
                    className={`rounded-lg px-2.5 py-1.5 font-semibold transition cursor-pointer ${
                      modelType === "sports"
                        ? "bg-blue-600 text-white"
                        : "text-[var(--text-secondary)] hover:bg-white/5"
                    }`}
                  >
                    Sports YOLOv11n
                  </button>
                  <button
                    type="button"
                    onClick={() => handleSelectModelType("ppe")}
                    className={`rounded-lg px-2.5 py-1.5 font-semibold transition cursor-pointer ${
                      modelType === "ppe"
                        ? "bg-teal-600 text-white"
                        : "text-[var(--text-secondary)] hover:bg-white/5"
                    }`}
                  >
                    Lab PPE YOLOv11n
                  </button>
                </div>
                {modelType === "ppe" && (
                  <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-[var(--text-primary)]">
                    <strong>Experimental Epoch 15 checkpoint:</strong> defaults to raw frames (
                    <code>enhance=off</code>, <code>conf=0.25</code>). <code>No Gloves</code> has 0 unseen test targets.
                  </div>
                )}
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

              {modelType === "ppe" && (
                <label className="flex items-center gap-2 rounded-lg border border-[var(--border-glass)] bg-white/5 px-3 py-1.5 text-xs cursor-pointer">
                  <input
                    type="checkbox"
                    checked={includeOshaGuidance}
                    onChange={(e) => setIncludeOshaGuidance(e.target.checked)}
                  />
                  <span className="text-[var(--text-primary)]">
                    Retrieve Referenced OSHA 3404 Guidance (Text RAG)
                  </span>
                </label>
              )}

              <button
                onClick={handleRunYoloUpload}
                disabled={analyzing || !selectedUpload}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-blue-600 to-indigo-600 px-4 py-2.5 text-xs font-semibold text-white disabled:opacity-50 cursor-pointer"
              >
                {analyzing ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                Extract Frames &amp; Run {modelType === "ppe" ? "Lab PPE YOLOv11" : "Sports YOLOv11"}
              </button>
            </GlassCard>

            {/* Dataset Test/Val Sample Runner */}
            <GlassCard className="lg:col-span-7 flex flex-col">
              {modelType === "ppe" ? (
                <>
                  <div className="flex items-center justify-between mb-3 gap-2">
                    <div>
                      <h3 className="text-base font-bold text-[var(--text-primary)]">
                        Prepared Sequence-Disjoint Lab PPE Frames (Valid 019 &amp; Test 001)
                      </h3>
                      <p className="text-xs text-[var(--text-muted)]">
                        Click any unseen-sequence PPE image to run Epoch 15 best.pt + OSHA 3404 reference retrieval
                      </p>
                    </div>
                    <Badge variant="emerald">
                      {(overview.ppe_dataset?.sample_images || []).length} PPE images
                    </Badge>
                  </div>

                  <div className="grid grid-cols-2 gap-2 sm:gap-3 sm:grid-cols-3 max-h-[370px] overflow-y-auto pr-1">
                    {(overview.ppe_dataset?.sample_images || []).map((img: any) => (
                      <div
                        key={img.rel_path}
                        className="group relative min-w-0 overflow-hidden rounded-xl border border-[var(--border-glass)] bg-black/25"
                      >
                        <div className="relative">
                          <img
                            src={img.url}
                            alt={`PPE ${img.split} sample frame ${img.name.split("_jpg")[0]}`}
                            loading="lazy"
                            className="h-28 w-full object-cover transition group-hover:scale-105"
                          />
                          <span
                            className={`absolute left-1.5 top-1.5 rounded px-1.5 py-0.5 text-[9px] font-semibold uppercase tracking-wide ${
                              img.split === "valid"
                                ? "bg-violet-600/90 text-white"
                                : "bg-cyan-700/90 text-white"
                            }`}
                          >
                            {img.split}
                          </span>
                        </div>
                        <div className="p-2 flex flex-col gap-1.5 sm:flex-row sm:items-center sm:justify-between sm:gap-1 text-[10px]">
                          <span
                            title={`${img.split}: ${img.name.split("_jpg")[0]}`}
                            className="truncate min-w-0 text-[var(--text-secondary)]"
                          >
                            {img.split}: {img.name.split("_jpg")[0]}
                          </span>
                          <button
                            onClick={() => handleRunDatasetImage(img.rel_path, "ppe")}
                            disabled={analyzing}
                            className="w-full sm:w-auto rounded-md bg-teal-600/90 px-2 py-1 sm:py-0.5 text-center text-white hover:bg-teal-500 cursor-pointer shrink-0"
                          >
                            Detect PPE
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <>
                  <div className="flex items-center justify-between mb-3">
                    <div>
                      <h3 className="text-base font-bold text-[var(--text-primary)]">
                        Roboflow Test &amp; Val Sports Dataset Frames
                      </h3>
                      <p className="text-xs text-[var(--text-muted)]">
                        Click any existing dataset image to run live YOLOv11n inference (best.pt)
                      </p>
                    </div>
                    <Badge variant="blue">{overview.yolo_dataset.sample_images.length} images</Badge>
                  </div>

                  <div className="grid grid-cols-2 gap-2 sm:gap-3 sm:grid-cols-3 max-h-[370px] overflow-y-auto pr-1">
                    {overview.yolo_dataset.sample_images.map((img: any) => (
                      <div
                        key={img.rel_path}
                        className="group relative min-w-0 overflow-hidden rounded-xl border border-[var(--border-glass)] bg-black/25"
                      >
                        <img
                          src={img.url}
                          alt={`${img.split} sample frame ${img.name.split("_mp4")[0]}`}
                          loading="lazy"
                          className="h-28 w-full object-cover transition group-hover:scale-105"
                        />
                        <div className="p-2 flex flex-col gap-1.5 sm:flex-row sm:items-center sm:justify-between sm:gap-1 text-[10px]">
                          <span
                            title={`${img.split}: ${img.name.split("_mp4")[0]}`}
                            className="truncate min-w-0 text-[var(--text-secondary)]"
                          >
                            {img.split}: {img.name.split("_mp4")[0]}
                          </span>
                          <button
                            onClick={() => handleRunDatasetImage(img.rel_path, "sports")}
                            disabled={analyzing}
                            className="w-full sm:w-auto rounded-md bg-blue-600/80 px-2 py-1 sm:py-0.5 text-center text-white hover:bg-blue-500 cursor-pointer shrink-0"
                          >
                            Detect
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </GlassCard>
          </div>

          {/* Active YOLO Detection Results + Extracted Frames Gallery */}
          {activeAnalysis && (
            <GlassCard glow className="space-y-4 overflow-hidden min-w-0">
              <div className="flex flex-wrap items-center justify-between gap-3 min-w-0">
                <div className="min-w-0 max-w-full">
                  <h3 className="text-base font-bold text-[var(--text-primary)] break-all">
                    Detection Results — {activeAnalysis.source}
                  </h3>
                  <p className="text-xs text-[var(--text-secondary)] break-words">
                    {activeAnalysis.summary}
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Badge variant={activeAnalysis.model_type === "ppe" ? "emerald" : "blue"}>
                    Model: {activeAnalysis.model_type === "ppe" ? "Lab PPE YOLOv11n" : "Sports YOLOv11n"}
                  </Badge>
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

              {activeAnalysis.model_type === "ppe" && activeAnalysis.ppe_assessment && (
                <div className="space-y-4 rounded-2xl border border-[var(--border-glass)] bg-white/5 p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h4 className="text-sm font-bold text-[var(--text-primary)]">
                        Model Observation — Advisory PPE Assessment
                      </h4>
                      <p className="text-[11px] text-[var(--text-muted)]">
                        {activeAnalysis.ppe_assessment.summary_disclaimer}
                      </p>
                    </div>
                    <Badge
                      variant={
                        activeAnalysis.ppe_assessment.overall_status === "Detected PPE"
                          ? "emerald"
                          : activeAnalysis.ppe_assessment.overall_status === "Possible PPE Concern"
                            ? "rose"
                            : "amber"
                      }
                    >
                      {activeAnalysis.ppe_assessment.overall_status}
                    </Badge>
                  </div>

                  <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                    {Object.entries(activeAnalysis.ppe_assessment.categories || {}).map(
                      ([ckey, cat]: any) => (
                        <div
                          key={ckey}
                          className="rounded-xl border border-[var(--border-glass)] bg-[var(--bg-secondary)]/70 p-3 text-xs space-y-1.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-semibold text-[var(--text-primary)]">
                              {cat.label}
                            </span>
                            <Badge
                              variant={
                                cat.status === "Detected PPE"
                                  ? "emerald"
                                  : cat.status === "Possible PPE Concern"
                                    ? "rose"
                                    : "amber"
                              }
                            >
                              {cat.status}
                            </Badge>
                          </div>
                          <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
                            {cat.detail}
                          </p>
                          {cat.benchmark_limitation && (
                            <p className="text-[10px] text-amber-400">
                              {cat.benchmark_limitation}
                            </p>
                          )}
                        </div>
                      )
                    )}
                  </div>

                  {activeAnalysis.ppe_assessment.conflict_resolutions?.length > 0 && (
                    <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs space-y-1">
                      <div className="font-semibold text-[var(--text-primary)]">
                        Conflict Resolution Notes
                      </div>
                      {activeAnalysis.ppe_assessment.conflict_resolutions.map((c: any, idx: number) => (
                        <div key={idx} className="text-[11px] text-[var(--text-secondary)]">
                          Frame {c.frame_index} [{c.timestamp}]: {c.reason} (
                          {c.positive_class} {(c.positive_max_conf * 100).toFixed(0)}% vs{" "}
                          {c.negative_class} {(c.negative_max_conf * 100).toFixed(0)}%, IoU {c.max_iou})
                        </div>
                      ))}
                    </div>
                  )}

                  {activeAnalysis.ppe_assessment.uncertainty_warnings?.length > 0 && (
                    <div className="rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs space-y-1">
                      <div className="font-semibold text-[var(--text-primary)]">
                        Uncertainty &amp; Image Quality Warnings
                      </div>
                      {activeAnalysis.ppe_assessment.uncertainty_warnings.map((w: string, i: number) => (
                        <div key={i} className="text-[11px] text-[var(--text-secondary)]">
                          • {w}
                        </div>
                      ))}
                    </div>
                  )}

                  {activeAnalysis.osha_guidance && (
                    <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/5 p-3.5 text-xs space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-bold text-[var(--text-primary)]">
                          Referenced OSHA Guidance (Text RAG — Informational Only)
                        </span>
                        <Badge variant="cyan">
                          {activeAnalysis.osha_guidance.citations?.length || 0} citation(s)
                        </Badge>
                      </div>
                      <p className="text-[11px] text-[var(--text-secondary)]">
                        {activeAnalysis.osha_guidance.observation_vs_guidance_note}{" "}
                        <strong>{activeAnalysis.osha_guidance.disclaimer}</strong>
                      </p>
                      {activeAnalysis.osha_guidance.citations?.length > 0 ? (
                        <div className="space-y-2">
                          {activeAnalysis.osha_guidance.citations.map((cit: any, idx: number) => (
                            <div
                              key={idx}
                              className="rounded-lg border border-[var(--border-glass)] bg-[var(--bg-secondary)]/80 p-2.5 space-y-1"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                                <span className="font-semibold text-cyan-400">
                                  {cit.document_name} · Page {cit.page_number}
                                </span>
                                <span className="text-[var(--text-muted)]">
                                  {cit.section || "Section N/A"} · score {cit.score} (triggered by:{" "}
                                  {(cit.triggered_by || []).join(", ")})
                                </span>
                              </div>
                              <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
                                {cit.excerpt}
                              </p>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <p className="text-[11px] text-[var(--text-muted)]">
                          {activeAnalysis.osha_guidance.explanation}
                        </p>
                      )}
                    </div>
                  )}
                </div>
              )}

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
                    className="cursor-pointer min-w-0 overflow-hidden rounded-xl border border-[var(--border-glass)] bg-black/30 hover:border-cyan-400/60 transition"
                  >
                    <img
                      src={previewUrl}
                      alt={`YOLOv11 detection frame ${fr.frame_index} at ${fr.timestamp}`}
                      loading="lazy"
                      className="h-40 w-full object-cover"
                    />
                    <div className="p-2.5 text-xs space-y-1 min-w-0">
                      <div className="flex items-center justify-between gap-2 min-w-0">
                        <span
                          title={fr.timestamp}
                          className="font-mono text-cyan-400 truncate min-w-0"
                        >
                          {fr.timestamp}
                        </span>
                        <span className="text-[var(--text-muted)] shrink-0">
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
                {modelType === "ppe"
                  ? "PPE YOLOv11n Training Metrics (16 Epochs · Best Epoch 15)"
                  : "YOLOv11n Training Metrics (20 Epochs)"}
              </h3>
              <p className="text-xs text-[var(--text-muted)] mb-3">
                {modelType === "ppe"
                  ? "Parsed directly from runs/detect/BeyondVision/ppe_detection/results.csv"
                  : "Parsed directly from runs/detect/BeyondVision/sports_detection/results.csv"}
              </p>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeYoloMetrics?.history || []}>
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
                {activeEvalArtifacts.map((art: any) => (
                  <div
                    key={art.url}
                    onClick={() => setLightboxFrame({ annotated_url: art.url, timestamp: art.title, detections: [] })}
                    className="cursor-pointer overflow-hidden rounded-xl border border-[var(--border-glass)] bg-black/25 hover:border-blue-400/50"
                  >
                    <img
                      src={art.url}
                      alt={`YOLOv11n validation chart: ${art.title}`}
                      loading="lazy"
                      className={
                        art.url?.endsWith(".svg")
                          ? "h-28 w-full object-contain bg-white/95 p-1"
                          : "h-28 w-full object-cover"
                      }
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
            ? modelType === "ppe"
              ? [
                  "Summarize detected PPE and uncertainties.",
                  "What OSHA guidance was referenced for these detections?",
                  "Explain any conflicting PPE observations.",
                ]
              : [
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
            <div className="flex items-center justify-between gap-2 min-w-0">
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <span className="text-sm font-bold text-[var(--text-primary)] break-all">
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
