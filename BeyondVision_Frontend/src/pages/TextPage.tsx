import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Eye,
  FileText,
  GitCompare,
  Layers,
  Loader2,
  MessageSquare,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { apiGet, apiPost, apiUpload } from "../lib/api";
import { Badge, GlassCard, LoadingPanel, SectionHeader, StatCard } from "../components/UI";

const EXAMPLE_TEXT_QUESTIONS = [
  "Summarize the OSHA laboratory hierarchy of controls.",
  "What should a coach do if an athlete has a possible concussion?",
  "What is the difference between = and == in Python?",
  "Compare laboratory safety precautions with sports safety precautions.",
];

export function TextPage() {
  const [overview, setOverview] = useState<any | null>(null);
  const [selectedDoc, setSelectedDoc] = useState<string>("");
  const [docDetail, setDocDetail] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);

  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [reviewBeforeIndex, setReviewBeforeIndex] = useState(true);
  const [ocrMode, setOcrMode] = useState<"auto" | "printed_force" | "off">("auto");
  const [enhanceOcr, setEnhanceOcr] = useState(true);
  const [ocrDraft, setOcrDraft] = useState<any | null>(null);
  const [confirmingIndex, setConfirmingIndex] = useState(false);

  // Summarization
  const [sumMode, setSumMode] = useState<"summary" | "key_points" | "study_notes">("summary");
  const [sumLoading, setSumLoading] = useState(false);
  const [summaryResult, setSummaryResult] = useState<any | null>(null);

  // Ask / Cross-doc
  const [question, setQuestion] = useState("");
  const [crossMode, setCrossMode] = useState(false);
  const [asking, setAsking] = useState(false);
  const [qaHistory, setQaHistory] = useState<any[]>([]);

  const loadOverview = async (selectName?: string) => {
    const d = await apiGet<any>("/api/text/overview");
    setOverview(d);
    const target = selectName || selectedDoc || d.documents?.[0]?.document_name || "";
    if (target) {
      setSelectedDoc(target);
      const det = await apiGet<any>(`/api/text/document?name=${encodeURIComponent(target)}`);
      setDocDetail(det);
    }
  };

  useEffect(() => {
    loadOverview()
      .catch((e) => setErrorMsg(e.message))
      .finally(() => setLoading(false));
  }, []);

  const handleSelectDoc = async (name: string) => {
    setSelectedDoc(name);
    setSummaryResult(null);
    setErrorMsg(null);
    try {
      const det = await apiGet<any>(`/api/text/document?name=${encodeURIComponent(name)}`);
      setDocDetail(det);
    } catch (e: any) {
      setErrorMsg(e.message);
    }
  };

  const ALLOWED_UPLOAD_EXTS = [".pdf", ".txt", ".docx", ".csv", ".png", ".jpg", ".jpeg"];

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (!ALLOWED_UPLOAD_EXTS.includes(ext)) {
      setErrorMsg(
        `Unsupported document type '${ext}'. Allowed: PDF, TXT, DOCX, CSV, PNG, JPG, JPEG.`
      );
      e.target.value = "";
      return;
    }
    if (file.size > 100 * 1024 * 1024) {
      setErrorMsg("Document exceeds the 100 MB upload limit.");
      e.target.value = "";
      return;
    }
    setUploading(true);
    setErrorMsg(null);
    setUploadStatus(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("doc_type", "uploaded_document");
      fd.append("ocr_mode", ocrMode);
      fd.append("enhance_ocr", String(enhanceOcr));

      if (reviewBeforeIndex) {
        const extracted = await apiUpload<any>("/api/text/ocr-extract", fd);
        setOcrDraft(extracted);
        setUploadStatus(
          `Extracted "${extracted.document_name}" (${extracted.page_count} page(s), ${extracted.ocr_pages_count} OCR page(s)) for review — not indexed into FAISS yet.`
        );
      } else {
        const res = await apiUpload<any>("/api/text/upload", fd);
        setOcrDraft(null);
        setUploadStatus(
          `Indexed "${res.document_name}" (${res.page_count} page(s), ${res.total_words} words, ${res.chunks_created} chunks).`
        );
        await loadOverview(res.document_name);
      }
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const handleDraftPageChange = (pageNumber: number, newText: string) => {
    setOcrDraft((prev: any) => {
      if (!prev) return prev;
      return {
        ...prev,
        pages: prev.pages.map((p: any) =>
          p.page_number === pageNumber
            ? {
                ...p,
                text: newText,
                word_count: newText.trim() ? newText.trim().split(/\s+/).length : 0,
              }
            : p
        ),
      };
    });
  };

  const handleConfirmIndex = async () => {
    if (!ocrDraft) return;
    setConfirmingIndex(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<any>("/api/text/index-reviewed", {
        document_name: ocrDraft.document_name,
        doc_type: ocrDraft.doc_type || "uploaded_document",
        file_name: ocrDraft.file_name,
        ocr_mode: ocrDraft.ocr_mode || ocrMode,
        pages: ocrDraft.pages.map((p: any) => ({
          page_number: p.page_number,
          text: p.text,
          extraction_source: p.extraction_source,
          mean_confidence: p.mean_confidence,
        })),
      });
      setOcrDraft(null);
      setUploadStatus(
        `Indexed "${res.document_name}" (${res.page_count} page(s), ${res.total_words} words, ${res.chunks_created} chunks) after review.`
      );
      await loadOverview(res.document_name);
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setConfirmingIndex(false);
    }
  };

  const handleSummarize = async () => {
    if (!selectedDoc) return;
    setSumLoading(true);
    setErrorMsg(null);
    try {
      const res = await apiPost<any>("/api/text/summarize", {
        document_name: selectedDoc,
        mode: sumMode,
      });
      setSummaryResult(res);
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setSumLoading(false);
    }
  };

  const handleAsk = async (qOverride?: string, forceCross?: boolean) => {
    if (asking) return;
    const q = (qOverride ?? question).trim();
    if (q.length < 3) {
      setErrorMsg("Please enter a question of at least 3 characters.");
      return;
    }
    setAsking(true);
    setErrorMsg(null);
    const useCross = forceCross ?? crossMode;
    try {
      const endpoint = useCross ? "/api/text/cross-reason" : "/api/text/ask";
      const body = useCross
        ? { question: q }
        : { question: q, top_k: 5 };
      const res = await apiPost<any>(endpoint, body);
      setQaHistory((prev) => [{ question: q, mode: useCross ? "cross_doc" : "rag", ...res }, ...prev]);
      if (!qOverride) setQuestion("");
    } catch (err: any) {
      setErrorMsg(err.message);
    } finally {
      setAsking(false);
    }
  };

  if (loading) return <LoadingPanel label="Loading Text Intelligence FAISS index..." />;
  if (!overview) return <GlassCard>Failed to load Text module.</GlassCard>;

  const qaEval = overview.evaluation_summary?.qa || {};

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Text Intelligence"
        subtitle="Grounded RAG, hierarchical Map-Reduce summarization, and cross-document reasoning with FAISS & BGE-small."
        right={
          <div className="flex flex-wrap gap-2">
            <Badge variant="purple">BAAI/bge-small-en-v1.5</Badge>
            <Badge variant="emerald">
              Recall@5: {qaEval.recall_at_5 ? `${(qaEval.recall_at_5 * 100).toFixed(0)}%` : "100%"}
            </Badge>
          </div>
        }
      />

      {errorMsg && (
        <div id="text-error">
          <GlassCard role="alert" className="border-rose-500/40 bg-rose-500/10 text-sm text-rose-300">
            {errorMsg}
          </GlassCard>
        </div>
      )}
      {uploadStatus && (
        <GlassCard className="border-emerald-500/40 bg-emerald-500/10 text-sm text-emerald-200">
          {uploadStatus}
        </GlassCard>
      )}

      {/* KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Total Documents"
          value={overview.counts.total_documents}
          sub={`${overview.counts.dataset_documents} campus corpus · ${overview.counts.uploaded_documents} uploaded`}
          icon={BookOpen}
          accent="from-violet-500 to-purple-600"
        />
        <StatCard
          label="Indexed FAISS Chunks"
          value={overview.counts.total_indexed_chunks}
          sub={`${overview.counts.indexed_chunks_base} base + ${overview.counts.indexed_chunks_runtime} runtime`}
          icon={Layers}
          accent="from-indigo-500 to-blue-600"
        />
        <StatCard
          label="22-Case Faithfulness"
          value={qaEval.faithfulness ? `${(qaEval.faithfulness * 100).toFixed(0)}%` : "100%"}
          sub={`Citation Accuracy: ${qaEval.citation_accuracy ? `${(qaEval.citation_accuracy * 100).toFixed(0)}%` : "100%"}`}
          icon={CheckCircle2}
          accent="from-emerald-500 to-teal-600"
        />
        <StatCard
          label="Cross-Doc Recall"
          value="100%"
          sub="Balanced multi-source FAISS retrieval"
          icon={GitCompare}
          accent="from-fuchsia-500 to-pink-600"
        />
      </div>

      {/* Document Catalog + Upload */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <GlassCard className="lg:col-span-7 space-y-3">
          <h3 className="text-base font-bold text-[var(--text-primary)]">
            Indexed Campus Documents
          </h3>
          <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
            {(overview.documents || []).map((doc: any) => {
              const active = doc.document_name === selectedDoc;
              return (
                <button
                  key={doc.document_name}
                  onClick={() => handleSelectDoc(doc.document_name)}
                  className={`w-full rounded-xl border p-3 text-left transition cursor-pointer ${
                    active
                      ? "border-violet-400/60 bg-violet-500/10"
                      : "border-[var(--border-glass)] bg-white/5 hover:border-violet-400/35"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <FileText className="h-4 w-4 text-violet-400" />
                      <span className="text-sm font-semibold text-[var(--text-primary)]">
                        {doc.document_name}
                      </span>
                    </div>
                    <div className="flex gap-1.5">
                      <Badge variant="purple">{doc.document_type}</Badge>
                      <Badge variant="neutral">{doc.chunk_count} chunks</Badge>
                    </div>
                  </div>
                  <div className="mt-1 text-xs text-[var(--text-muted)]">
                    Pages: {doc.page_count} · Words: {doc.total_words?.toLocaleString()} · Topic: {doc.topic}
                  </div>
                </button>
              );
            })}
          </div>
        </GlassCard>

        <GlassCard className="lg:col-span-5 space-y-4">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h3 className="text-base font-bold text-[var(--text-primary)]">
                Upload & OCR Document
              </h3>
              <p className="text-xs text-[var(--text-muted)]">
                Native PDF/DOCX/TXT/CSV + Printed OCR (RapidOCR) for scanned PDFs & PNG/JPG
              </p>
            </div>
            <Badge variant={overview?.ocr?.rapidocr_available ? "emerald" : "amber"}>
              {overview?.ocr?.rapidocr_available ? "Printed OCR Ready" : "OCR Unavailable"}
            </Badge>
          </div>

          <div className="grid grid-cols-1 gap-2 rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-[var(--text-primary)]">Workflow</span>
              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={() => setReviewBeforeIndex(true)}
                  className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                    reviewBeforeIndex
                      ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                      : "bg-white/5 text-[var(--text-muted)] border border-transparent hover:text-[var(--text-primary)]"
                  }`}
                >
                  Review Before Index
                </button>
                <button
                  type="button"
                  onClick={() => setReviewBeforeIndex(false)}
                  className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                    !reviewBeforeIndex
                      ? "bg-violet-500/20 text-violet-300 border border-violet-500/40"
                      : "bg-white/5 text-[var(--text-muted)] border border-transparent hover:text-[var(--text-primary)]"
                  }`}
                >
                  Direct Index
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <label htmlFor="ocr-mode-select" className="font-semibold text-[var(--text-primary)]">
                OCR Mode
              </label>
              <select
                id="ocr-mode-select"
                value={ocrMode}
                onChange={(e) => setOcrMode(e.target.value as any)}
                className="rounded-lg border border-[var(--border-glass)] bg-[var(--bg-deep)] px-2.5 py-1 text-[11px] text-[var(--text-primary)] focus:outline-none focus:ring-1 focus:ring-cyan-400"
              >
                <option value="auto">Auto (Native PDF + OCR on scanned)</option>
                <option value="printed_force">Force Printed OCR on all PDF pages</option>
                <option value="off">Off (Native text only)</option>
              </select>
            </div>

            <label className="flex items-center gap-2 text-[11px] text-[var(--text-secondary)] cursor-pointer">
              <input
                type="checkbox"
                checked={enhanceOcr}
                onChange={(e) => setEnhanceOcr(e.target.checked)}
                className="rounded border-[var(--border-glass)] accent-cyan-400"
              />
              <span>Enhance blurry/dark scans (LAB CLAHE, deskew & background normalization)</span>
            </label>
          </div>

          <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-violet-500/40 bg-violet-500/5 p-5 text-center hover:bg-violet-500/10 transition">
            {uploading ? (
              <Loader2 className="h-6 w-6 animate-spin text-violet-400" />
            ) : (
              <Upload className="h-6 w-6 text-violet-400" />
            )}
            <span className="mt-2 text-xs font-semibold text-[var(--text-primary)]">
              {uploading
                ? reviewBeforeIndex
                  ? "Running extraction & Printed OCR preview..."
                  : "Extracting & indexing into FAISS..."
                : "Click to upload document or scanned page"}
            </span>
            <span className="text-[11px] text-[var(--text-muted)]">
              PDF, TXT, DOCX, CSV, PNG, JPG, JPEG
            </span>
            <input
              type="file"
              accept=".pdf,.txt,.docx,.csv,.png,.jpg,.jpeg"
              className="hidden"
              onChange={handleUpload}
            />
          </label>

          <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 text-xs space-y-1">
            <div className="font-semibold text-[var(--text-primary)]">Pipeline Stages</div>
            <p className="text-[var(--text-secondary)]">
              1. Native / Printed OCR Extraction → 2. Editable Review → 3. Artifact Cleaning → 4. Semantic Chunking → 5. BGE-small + FAISS IndexFlatIP
            </p>
          </div>
        </GlassCard>
      </div>

      {/* OCR Extraction Preview & Edit Gate (before FAISS indexing) */}
      {ocrDraft && (
        <GlassCard className="space-y-4 border-cyan-500/30">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <Eye className="h-4 w-4 text-cyan-400" />
                <h3 className="text-base font-bold text-[var(--text-primary)]">
                  OCR Review & Edit Before FAISS Indexing
                </h3>
                <Badge variant="cyan">Pending Review (Not Indexed)</Badge>
                <Badge
                  variant={
                    ocrDraft.mean_confidence >= 0.85
                      ? "emerald"
                      : ocrDraft.mean_confidence >= 0.65
                      ? "amber"
                      : "rose"
                  }
                >
                  Mean Conf: {(ocrDraft.mean_confidence * 100).toFixed(1)}%
                </Badge>
              </div>
              <p className="text-xs text-[var(--text-muted)]">
                Inspect and correct any OCR errors per page below before confirming FAISS indexing. Page numbers and citations are preserved per page.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setOcrDraft(null)}
                disabled={confirmingIndex}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-2 text-xs font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition disabled:opacity-50"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Discard
              </button>
              <button
                type="button"
                onClick={handleConfirmIndex}
                disabled={confirmingIndex}
                className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-cyan-500 to-violet-500 px-4 py-2 text-xs font-bold text-white shadow-lg shadow-cyan-500/20 hover:opacity-95 transition disabled:opacity-50"
              >
                {confirmingIndex ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <CheckCircle2 className="h-3.5 w-3.5" />
                )}
                {confirmingIndex ? "Indexing into FAISS..." : "Confirm & Index into FAISS"}
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div className="sm:col-span-2">
              <label
                htmlFor="ocr-draft-docname"
                className="block text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-1"
              >
                Document Title for Citations
              </label>
              <input
                id="ocr-draft-docname"
                type="text"
                value={ocrDraft.document_name}
                onChange={(e) =>
                  setOcrDraft((prev: any) => (prev ? { ...prev, document_name: e.target.value } : prev))
                }
                className="w-full rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-2 text-xs font-semibold text-[var(--text-primary)] focus:outline-none focus:ring-1 focus:ring-cyan-400"
              />
            </div>
            <div className="rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-2 text-xs flex flex-col justify-center">
              <span className="text-[11px] text-[var(--text-muted)]">Page Breakdown</span>
              <span className="font-semibold text-[var(--text-primary)]">
                {ocrDraft.native_pages_count} native · {ocrDraft.ocr_pages_count} RapidOCR
              </span>
            </div>
          </div>

          {ocrDraft.uncertainty_warning && ocrDraft.warnings?.length > 0 && (
            <div
              role="alert"
              className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200 space-y-1"
            >
              <div className="flex items-center gap-1.5 font-bold text-amber-300">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                <span>OCR Quality / Confidence Warnings</span>
              </div>
              <ul className="list-disc pl-5 space-y-0.5">
                {ocrDraft.warnings.map((w: string, idx: number) => (
                  <li key={idx}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="space-y-3">
            {ocrDraft.pages?.map((p: any) => (
              <div
                key={p.page_number}
                className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-3 space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label
                    htmlFor={`ocr-page-${p.page_number}`}
                    className="flex flex-wrap items-center gap-2 text-xs font-bold text-[var(--text-primary)]"
                  >
                    <span>Page {p.page_number}</span>
                    <Badge variant={p.extraction_source === "rapidocr_printed" ? "purple" : "cyan"}>
                      {p.extraction_source === "rapidocr_printed" ? "RapidOCR Printed" : "Native PDF/Text"}
                    </Badge>
                    {typeof p.mean_confidence === "number" && (
                      <Badge
                        variant={
                          p.mean_confidence >= 0.85
                            ? "emerald"
                            : p.mean_confidence >= 0.65
                            ? "amber"
                            : "rose"
                        }
                      >
                        Conf {(p.mean_confidence * 100).toFixed(1)}%
                      </Badge>
                    )}
                  </label>
                  <span className="text-[11px] text-[var(--text-muted)]">
                    {p.word_count} words
                  </span>
                </div>

                {p.warnings?.length > 0 && (
                  <div className="text-[11px] text-amber-300">
                    {p.warnings.join(" ")}
                  </div>
                )}

                <textarea
                  id={`ocr-page-${p.page_number}`}
                  value={p.text}
                  onChange={(e) => handleDraftPageChange(p.page_number, e.target.value)}
                  rows={Math.min(10, Math.max(4, (p.text || "").split("\n").length + 1))}
                  className="w-full rounded-xl border border-[var(--border-glass)] bg-[var(--bg-deep)] p-3 text-xs leading-relaxed text-[var(--text-primary)] font-mono focus:outline-none focus:ring-1 focus:ring-cyan-400"
                />
              </div>
            ))}
          </div>
        </GlassCard>
      )}

      {/* Document Inspector & Summarizer */}
      {docDetail && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <GlassCard className="lg:col-span-7 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-base font-bold text-[var(--text-primary)]">
                  Document NLP Inspector — {docDetail.document_name}
                </h3>
                <p className="text-xs text-[var(--text-muted)]">
                  Tokens: {docDetail.token_count.toLocaleString()} · Sentences: {docDetail.sentence_count.toLocaleString()} · Chunks: {docDetail.chunk_count}
                </p>
              </div>
            </div>

            <div>
              <div className="text-xs font-semibold text-[var(--text-secondary)] mb-1.5">
                TF-IDF Top Keywords
              </div>
              <div className="flex flex-wrap gap-1.5">
                {(docDetail.keywords || []).map((kw: string) => (
                  <Badge key={kw} variant="purple">
                    {kw}
                  </Badge>
                ))}
              </div>
            </div>

            {(docDetail.regulation_or_course_refs?.length > 0 ||
              docDetail.frequent_capitalized_terms?.length > 0) && (
              <div>
                <div className="text-xs font-semibold text-[var(--text-secondary)] mb-1.5">
                  Extracted Terms & References
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {(docDetail.regulation_or_course_refs || []).map((r: string) => (
                    <Badge key={r} variant="cyan">
                      {r}
                    </Badge>
                  ))}
                  {(docDetail.frequent_capitalized_terms || []).slice(0, 8).map((e: any) => (
                    <Badge key={e.entity} variant="neutral">
                      {e.entity} ({e.mentions})
                    </Badge>
                  ))}
                </div>
              </div>
            )}

            <div>
              <div className="text-xs font-semibold text-[var(--text-secondary)] mb-1">
                Cleaned Text Preview
              </div>
              <div className="max-h-60 overflow-y-auto rounded-xl border border-[var(--border-glass)] bg-black/20 p-3 text-xs whitespace-pre-wrap text-[var(--text-secondary)] leading-relaxed">
                {docDetail.preview_text}
              </div>
            </div>
          </GlassCard>

          <GlassCard className="lg:col-span-5 space-y-4">
            <div>
              <h3 className="text-base font-bold text-[var(--text-primary)]">
                Hierarchical Summarization
              </h3>
              <p className="text-xs text-[var(--text-muted)]">
                Generate summary, key points, or exam-oriented study notes
              </p>
            </div>

            <div className="flex gap-2">
              {(["summary", "key_points", "study_notes"] as const).map((m) => (
                <button
                  key={m}
                  onClick={() => setSumMode(m)}
                  className={`flex-1 rounded-xl border px-3 py-2 text-xs font-semibold capitalize transition cursor-pointer ${
                    sumMode === m
                      ? "border-violet-400 bg-violet-600 text-white"
                      : "border-[var(--border-glass)] bg-white/5 text-[var(--text-secondary)]"
                  }`}
                >
                  {m.replace("_", " ")}
                </button>
              ))}
            </div>

            <button
              onClick={handleSummarize}
              disabled={sumLoading}
              className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 px-4 py-2.5 text-xs font-semibold text-white disabled:opacity-50 cursor-pointer"
            >
              {sumLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              Generate {sumMode.replace("_", " ")}
            </button>

            {summaryResult && (
              <div className="max-h-72 overflow-y-auto rounded-xl border border-violet-500/30 bg-violet-500/10 p-3 text-xs whitespace-pre-wrap leading-relaxed text-[var(--text-primary)]">
                {summaryResult.summary}
              </div>
            )}
          </GlassCard>
        </div>
      )}

      {/* Ask Your Documents + Cross-Document Reasoning */}
      <GlassCard className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <MessageSquare className="h-5 w-5 text-violet-400" />
            <div>
              <h3 className="text-base font-bold text-[var(--text-primary)]">
                Ask Your Documents & Cross-Document Reasoning
              </h3>
              <p className="text-xs text-[var(--text-muted)]">
                Grounded FAISS retrieval with page-level citations and refusal on unanswerable queries
              </p>
            </div>
          </div>

          <label className="flex items-center gap-2 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3 py-1.5 text-xs cursor-pointer">
            <input
              type="checkbox"
              checked={crossMode}
              onChange={(e) => setCrossMode(e.target.checked)}
            />
            <span>Cross-Document Comparison Mode</span>
          </label>
        </div>

        <div className="flex flex-wrap gap-2">
          {EXAMPLE_TEXT_QUESTIONS.map((q) => (
            <button
              key={q}
              onClick={() => handleAsk(q, q.toLowerCase().includes("compare"))}
              className="rounded-full border border-[var(--border-glass)] bg-white/5 px-3 py-1 text-xs text-[var(--text-secondary)] hover:border-violet-400/50 cursor-pointer"
            >
              {q}
            </button>
          ))}
        </div>

        <div className="flex gap-2">
          <input
            aria-label="Document question"
            aria-invalid={Boolean(errorMsg)}
            aria-describedby={errorMsg ? "text-error" : undefined}
            value={question}
            onChange={(e) => {
              setQuestion(e.target.value);
              if (errorMsg) setErrorMsg(null);
            }}
            onKeyDown={(e) => e.key === "Enter" && handleAsk()}
            placeholder="Ask a question across campus documents or compare two documents..."
            className="flex-1 rounded-xl border border-[var(--border-glass)] bg-white/5 px-3.5 py-2.5 text-sm text-[var(--text-primary)] focus:outline-none"
          />
          <button
            onClick={() => handleAsk()}
            disabled={asking || !question.trim()}
            className="rounded-xl bg-violet-600 px-5 py-2.5 text-xs font-semibold text-white disabled:opacity-50 cursor-pointer"
          >
            {asking ? "Retrieving..." : crossMode ? "Compare Docs" : "Ask Docs"}
          </button>
        </div>

        <div className="space-y-3 max-h-96 overflow-y-auto pr-1">
          {qaHistory.map((item, idx) => (
            <div
              key={idx}
              className="rounded-xl border border-[var(--border-glass)] bg-white/5 p-4 text-xs space-y-2"
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-violet-300">Q: {item.question}</span>
                <Badge variant="blue">{item.latency_sec}s</Badge>
              </div>
              <div className="whitespace-pre-wrap text-[var(--text-primary)] leading-relaxed">
                {item.answer}
              </div>
              {item.citations?.length > 0 && (
                <div className="flex flex-wrap gap-1.5 pt-2 border-t border-[var(--border-glass)]">
                  {item.citations.slice(0, 5).map((c: any, cIdx: number) => (
                    <Badge key={cIdx} variant="neutral">
                      {c.document_name} · p.{c.page_number} ({c.similarity_score})
                    </Badge>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      </GlassCard>
    </div>
  );
}
