"""Phase 3 Evaluation & Feasibility Benchmark:
- Stage A: Printed RapidOCR CER/WER (clean vs dark/blurry/skewed with/without preprocessing)
- Stage B: Mixed native+scanned PDF -> isolated FAISS retrieval & page-citation accuracy
- Stage C: CPU feasibility benchmark of microsoft/trocr-small-handwritten (line segmentation, RAM, latency, CER/WER)
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf

BACKEND_DIR = Path(__file__).resolve().parents[1]
TEXT_MOD_DIR = BACKEND_DIR.parent / "BeyondVision_Text_Trained" / "02_Source_Code" / "Text_Module"
for p in (str(BACKEND_DIR), str(TEXT_MOD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.services import ocr_service  # noqa: E402


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        a_i = seq_a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if a_i == seq_b[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def compute_cer_wer(reference: str, hypothesis: str) -> tuple[float, float]:
    ref_norm = " ".join(reference.strip().split())
    hyp_norm = " ".join(hypothesis.strip().split())
    cer = _levenshtein(ref_norm, hyp_norm) / max(1, len(ref_norm))
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    wer = _levenshtein(ref_words, hyp_words) / max(1, len(ref_words))
    return round(cer, 4), round(wer, 4)


def get_process_rss_mb() -> float:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 2)
    except Exception:
        pass
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 ** 2), 2)
    return 0.0


def _render_printed_lines_bgr(lines: list[str], w: int = 1280, line_h: int = 72) -> np.ndarray:
    h = 90 + line_h * len(lines)
    img = np.full((h, w, 3), 246, dtype=np.uint8)
    for idx, ln in enumerate(lines):
        y = 75 + idx * line_h
        cv2.putText(
            img,
            ln,
            (50, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (22, 24, 28),
            2,
            cv2.LINE_AA,
        )
    return img


def _degrade_document_scan(bgr: np.ndarray, angle_deg: float = -2.4) -> np.ndarray:
    h, w = bgr.shape[:2]
    # Rotate slightly (skew), darken with uneven lighting vignette, and blur slightly
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    skewed = cv2.warpAffine(bgr, M, (w, h), borderValue=(215, 215, 210))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = 0.58 + 0.35 * np.exp(-((xx - w * 0.45) ** 2 / (2 * (w * 0.42) ** 2) + (yy - h * 0.4) ** 2 / (2 * (h * 0.45) ** 2)))
    darkened = np.clip(skewed.astype(np.float32) * illum[:, :, None] - 32.0, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(darkened, (5, 5), 1.15)
    return blurred


def evaluate_stage_a_printed_ocr() -> dict[str, Any]:
    print("\n=== STAGE A: PRINTED OCR (RapidOCR) EVALUATION ===")
    if not ocr_service.is_rapidocr_available():
        print("RapidOCR unavailable; skipping Stage A.")
        return {"available": False}

    ref_lines = [
        "OSHA Laboratory Safety Protocol Section 4",
        "Chemical fume hoods must maintain 100 fpm face velocity.",
        "Store flammable solvents inside grounded safety cabinets.",
        "Always wear ANSI Z87 splash goggles during transfers.",
    ]
    ref_text = " ".join(ref_lines)

    clean_bgr = _render_printed_lines_bgr(ref_lines)
    degraded_bgr = _degrade_document_scan(clean_bgr, angle_deg=-2.4)
    severe_bgr = cv2.GaussianBlur(degraded_bgr, (25, 25), 6.5)

    res_clean = ocr_service.run_printed_ocr_on_bgr(clean_bgr, enhance=False)
    res_deg_raw = ocr_service.run_printed_ocr_on_bgr(degraded_bgr, enhance=False)
    res_deg_enh = ocr_service.run_printed_ocr_on_bgr(degraded_bgr, enhance=True)
    res_severe = ocr_service.run_printed_ocr_on_bgr(severe_bgr, enhance=True)

    cer_clean, wer_clean = compute_cer_wer(ref_text, res_clean["text"])
    cer_raw, wer_raw = compute_cer_wer(ref_text, res_deg_raw["text"])
    cer_enh, wer_enh = compute_cer_wer(ref_text, res_deg_enh["text"])
    cer_sev, wer_sev = compute_cer_wer(ref_text, res_severe["text"])

    rows = [
        ("Clean printed PNG (enhance=False)", cer_clean, wer_clean, res_clean["mean_confidence"], res_clean["latency_sec"], res_clean["uncertainty_warning"]),
        ("Degraded dark/skewed/blurry (enhance=False)", cer_raw, wer_raw, res_deg_raw["mean_confidence"], res_deg_raw["latency_sec"], res_deg_raw["uncertainty_warning"]),
        ("Degraded dark/skewed/blurry (enhance=True)", cer_enh, wer_enh, res_deg_enh["mean_confidence"], res_deg_enh["latency_sec"], res_deg_enh["uncertainty_warning"]),
        ("Severely blurred control (enhance=True)", cer_sev, wer_sev, res_severe["mean_confidence"], res_severe["latency_sec"], res_severe["uncertainty_warning"]),
    ]
    for name, cer, wer, conf, lat, warn in rows:
        print(f"- {name}: CER={cer:.4f}, WER={wer:.4f}, mean_conf={conf:.4f}, latency={lat:.3f}s, warning={warn}")

    return {
        "available": True,
        "clean": {"cer": cer_clean, "wer": wer_clean, "conf": res_clean["mean_confidence"], "latency": res_clean["latency_sec"]},
        "degraded_raw": {"cer": cer_raw, "wer": wer_raw, "conf": res_deg_raw["mean_confidence"], "latency": res_deg_raw["latency_sec"]},
        "degraded_enhanced": {"cer": cer_enh, "wer": wer_enh, "conf": res_deg_enh["mean_confidence"], "latency": res_deg_enh["latency_sec"]},
        "severe_blur_warning_triggered": res_severe["uncertainty_warning"],
    }


def evaluate_stage_b_mixed_pdf_rag() -> dict[str, Any]:
    print("\n=== STAGE B: MIXED NATIVE + SCANNED PDF -> ISOLATED FAISS CITATION CHECK ===")
    if not ocr_service.is_rapidocr_available():
        print("RapidOCR unavailable; skipping Stage B.")
        return {"available": False}

    import faiss
    from chunking import _chunk_prose_doc
    from embeddings import EmbeddingEngine
    from text_cleaning import clean_page_text

    p1_ref = "MIT Lecture 1 Note. Finite step-by-step declarative versus imperative knowledge forms algorithm foundations."
    p2_lines = [
        "Laboratory Chemical Storage",
        "Corrosive nitric acid must remain inside ventilated poly trays.",
    ]
    p3_lines = [
        "Campus Athletics Hydration Rule",
        "Outdoor practice athletes require chilled water breaks every 20 minutes.",
    ]

    p2_png = cv2.imencode(".png", _render_printed_lines_bgr(p2_lines))[1].tobytes()
    p3_png = cv2.imencode(".png", _degrade_document_scan(_render_printed_lines_bgr(p3_lines), angle_deg=-1.8))[1].tobytes()

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / "Mixed_Campus_Handbook.pdf"
        doc = pymupdf.open()
        pg1 = doc.new_page(width=792, height=612)
        pg1.insert_text((50, 90), p1_ref, fontsize=14)
        pg2 = doc.new_page(width=792, height=612)
        pg2.insert_image(pymupdf.Rect(30, 60, 760, 320), stream=p2_png)
        pg3 = doc.new_page(width=792, height=612)
        pg3.insert_image(pymupdf.Rect(30, 60, 760, 320), stream=p3_png)
        doc.save(pdf_path)
        doc.close()

        extracted = ocr_service.extract_pages_with_ocr(pdf_path, ocr_mode="auto", enhance_ocr=True)
        print(
            f"- Extracted pages={extracted['page_count']} (native={extracted['native_pages_count']}, "
            f"ocr={extracted['ocr_pages_count']}), mean_conf={extracted['mean_confidence']:.4f}"
        )

        # Build isolated in-memory FAISS index preserving strict page boundaries per page
        chunks: list[dict[str, Any]] = []
        for p in extracted["pages"]:
            c_txt = clean_page_text(p["text"], doc_type="uploaded_document", page_number=p["page_number"])
            single_doc = {
                "file_name": pdf_path.name,
                "document_name": extracted["document_name"],
                "document_type": "uploaded_document",
                "default_topic": "Mixed PDF Evaluation",
                "page_count": 1,
                "total_words": len(c_txt.split()),
                "pages": [{
                    "page_number": p["page_number"],
                    "char_count": len(c_txt),
                    "word_count": len(c_txt.split()),
                    "text": c_txt,
                }],
            }
            pg_chunks = _chunk_prose_doc(single_doc) or [{
                "document_name": extracted["document_name"],
                "document_type": "uploaded_document",
                "page_number": str(p["page_number"]),
                "section": f"Page {p['page_number']}",
                "topic": "Mixed PDF Evaluation",
                "chunk_id": f"eval_p{p['page_number']}_001",
                "text": c_txt,
                "pages": [p["page_number"]],
                "word_count": len(c_txt.split()),
            }]
            for ch in pg_chunks:
                ch["page_number"] = str(p["page_number"])
                ch["pages"] = [p["page_number"]]
            chunks.extend(pg_chunks)

        engine = EmbeddingEngine()
        vecs = engine.embed_documents([f"{c['document_name']} | {c['section']}\n{c['text']}" for c in chunks])
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)

        qa_eval = [
            ("What distinguishes declarative and imperative knowledge in algorithms?", "1"),
            ("How should corrosive nitric acid be stored in the laboratory?", "2"),
            ("How often do outdoor practice athletes require water breaks?", "3"),
        ]
        hits_top1 = 0
        hits_top3 = 0
        for q, expected_pg in qa_eval:
            qv = engine.embed_query(q)
            if qv.ndim == 1:
                qv = qv[None, :]
            scores, ids = index.search(qv, min(3, len(chunks)))
            got_pages = [str(chunks[i]["page_number"]) for i in ids[0] if 0 <= i < len(chunks)]
            if got_pages and got_pages[0] == expected_pg:
                hits_top1 += 1
            if expected_pg in got_pages:
                hits_top3 += 1
            print(f"- Query target Page {expected_pg}: top-3 cited pages={got_pages} (scores={[round(float(s), 3) for s in scores[0]]})")

        return {
            "available": True,
            "native_pages": extracted["native_pages_count"],
            "ocr_pages": extracted["ocr_pages_count"],
            "mean_conf": extracted["mean_confidence"],
            "citation_top1": f"{hits_top1}/{len(qa_eval)}",
            "citation_recall_at_3": f"{hits_top3}/{len(qa_eval)}",
        }


def _segment_lines_horizontal_projection(bgr: np.ndarray, min_height: int = 16, pad: int = 10) -> list[np.ndarray]:
    """Segment horizontal text lines using adaptive thresholding + row ink density projection."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11)
    # Dilate slightly horizontally to connect glyphs inside each line
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (24, 3))
    dil = cv2.dilate(bw, kernel, iterations=1)
    row_ink = np.sum(dil > 0, axis=1)
    thresh = max(8, int(bgr.shape[1] * 0.01))

    h, w = bgr.shape[:2]
    lines: list[np.ndarray] = []
    in_band = False
    y0 = 0
    for y in range(h):
        if row_ink[y] > thresh and not in_band:
            in_band = True
            y0 = y
        elif row_ink[y] <= thresh and in_band:
            in_band = False
            if y - y0 >= min_height:
                lines.append(bgr[max(0, y0 - pad):min(h, y + pad), :])
    if in_band and h - y0 >= min_height:
        lines.append(bgr[max(0, y0 - pad):h, :])
    return lines


def _render_synthetic_handwritten_samples() -> tuple[list[tuple[str, np.ndarray]], np.ndarray, str, str]:
    """Generate representative synthetic cursive/script handwritten-style lines using Pillow + Windows script fonts."""
    from PIL import Image, ImageDraw, ImageFont

    font_candidates = [
        (r"C:\Windows\Fonts\segoesc.ttf", "Segoe Script (synthetic cursive font)"),
        (r"C:\Windows\Fonts\segoepr.ttf", "Segoe Print (synthetic hand-print font)"),
        (r"C:\Windows\Fonts\Inkfree.ttf", "Ink Free (synthetic handwriting font)"),
        (r"C:\Windows\Fonts\comic.ttf", "Comic Sans (synthetic informal font)"),
    ]
    chosen_font_path = None
    font_label = "Pillow default bitmap font"
    for fpath, flabel in font_candidates:
        if Path(fpath).exists():
            chosen_font_path = fpath
            font_label = flabel
            break

    font = ImageFont.truetype(chosen_font_path, 42) if chosen_font_path else ImageFont.load_default()

    sample_texts = [
        "Wear safety goggles in the lab",
        "Check CO2 ventilation before class",
        "Record lecture notes on page two",
        "Stop practice if dizziness occurs",
    ]

    line_samples: list[tuple[str, np.ndarray]] = []
    for txt in sample_texts:
        pil_img = Image.new("RGB", (980, 96), (248, 246, 240))
        draw = ImageDraw.Draw(pil_img)
        draw.text((28, 18), txt, fill=(28, 35, 58), font=font)
        bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        # Mild shear + slight blur to mimic pen-on-paper irregularity
        M = np.float32([[1, -0.05, 8], [0, 1, 0]])
        bgr = cv2.warpAffine(bgr, M, (bgr.shape[1], bgr.shape[0]), borderValue=(248, 246, 240))
        bgr = cv2.GaussianBlur(bgr, (3, 3), 0.6)
        line_samples.append((txt, bgr))

    # Multi-line stacked page image from those 4 lines to test line segmentation impact
    multi_page = np.vstack([img for _, img in line_samples])
    full_ref = " ".join(sample_texts)
    return line_samples, multi_page, full_ref, font_label


def evaluate_stage_c_trocr_feasibility() -> dict[str, Any]:
    print("\n=== STAGE C: HANDWRITING FEASIBILITY BENCHMARK (microsoft/trocr-small-handwritten ON CPU) ===")
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    model_id = "microsoft/trocr-small-handwritten"
    rss_before_mb = get_process_rss_mb()
    print(f"- Hardware: CPU cores={os.cpu_count()}, CUDA={torch.cuda.is_available()}, baseline RSS={rss_before_mb} MB")

    line_samples, multi_page_bgr, full_ref, font_label = _render_synthetic_handwritten_samples()
    print(f"- Sample source: {font_label} (4 synthetic handwriting-style lines; not a human IAM benchmark)")

    t_load_0 = time.perf_counter()
    try:
        processor = TrOCRProcessor.from_pretrained(model_id)
    except (ValueError, ImportError) as exc:
        print(f"- BLOCKED (missing optional tokenizer dependency): {exc}")
        return {
            "available": False,
            "model_id": model_id,
            "font_source": font_label,
            "rss_before_mb": rss_before_mb,
            "blocker": str(exc),
        }
    model = VisionEncoderDecoderModel.from_pretrained(model_id)
    model.eval()
    load_sec = round(time.perf_counter() - t_load_0, 2)
    rss_after_load_mb = get_process_rss_mb()
    ram_delta_mb = round(max(0.0, rss_after_load_mb - rss_before_mb), 2)
    print(f"- Loaded {model_id} in {load_sec}s; RSS after load={rss_after_load_mb} MB (+{ram_delta_mb} MB delta)")

    # 1) Direct TrOCR on isolated ground-truth line crops
    line_hyps: list[str] = []
    line_latencies: list[float] = []
    with torch.no_grad():
        for idx, (ref, bgr) in enumerate(line_samples, start=1):
            pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            t0 = time.perf_counter()
            pixel_values = processor(images=pil, return_tensors="pt").pixel_values
            generated_ids = model.generate(pixel_values, max_new_tokens=64)
            pred = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            dt = time.perf_counter() - t0
            line_latencies.append(dt)
            line_hyps.append(pred)
            c_i, w_i = compute_cer_wer(ref, pred)
            print(f"  * Isolated line {idx}: ref='{ref}' | pred='{pred}' | CER={c_i:.4f}, WER={w_i:.4f}, time={dt:.3f}s")

    iso_hyp_all = " ".join(line_hyps)
    iso_cer, iso_wer = compute_cer_wer(full_ref, iso_hyp_all)

    # 2) Unsegmented multi-line page vs Projection-segmented multi-line page
    t_unseg = time.perf_counter()
    with torch.no_grad():
        pil_full = Image.fromarray(cv2.cvtColor(multi_page_bgr, cv2.COLOR_BGR2RGB))
        px_full = processor(images=pil_full, return_tensors="pt").pixel_values
        ids_full = model.generate(px_full, max_new_tokens=96)
        unseg_pred = processor.batch_decode(ids_full, skip_special_tokens=True)[0].strip()
    unseg_sec = round(time.perf_counter() - t_unseg, 3)
    unseg_cer, unseg_wer = compute_cer_wer(full_ref, unseg_pred)

    t_seg0 = time.perf_counter()
    seg_crops = _segment_lines_horizontal_projection(multi_page_bgr)
    seg_preds: list[str] = []
    with torch.no_grad():
        for crop in seg_crops:
            pil_c = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            px_c = processor(images=pil_c, return_tensors="pt").pixel_values
            ids_c = model.generate(px_c, max_new_tokens=64)
            seg_preds.append(processor.batch_decode(ids_c, skip_special_tokens=True)[0].strip())
    seg_total_sec = round(time.perf_counter() - t_seg0, 3)
    seg_hyp_all = " ".join(seg_preds)
    seg_cer, seg_wer = compute_cer_wer(full_ref, seg_hyp_all)
    rss_peak_mb = get_process_rss_mb()

    print(f"- Isolated lines aggregate (4 lines): CER={iso_cer:.4f}, WER={iso_wer:.4f}, avg_sec_per_line={np.mean(line_latencies):.3f}s")
    print(f"- Multi-line WITHOUT segmentation: pred='{unseg_pred}' -> CER={unseg_cer:.4f}, WER={unseg_wer:.4f}, time={unseg_sec}s")
    print(f"- Multi-line WITH projection line segmentation ({len(seg_crops)} lines detected): CER={seg_cer:.4f}, WER={seg_wer:.4f}, total_page_time={seg_total_sec}s")
    print(f"- Process RSS peak after TrOCR inference: {rss_peak_mb} MB")

    return {
        "model_id": model_id,
        "font_source": font_label,
        "load_sec": load_sec,
        "rss_before_mb": rss_before_mb,
        "rss_after_load_mb": rss_after_load_mb,
        "ram_delta_mb": ram_delta_mb,
        "rss_peak_mb": rss_peak_mb,
        "avg_sec_per_line": round(float(np.mean(line_latencies)), 3),
        "isolated_lines_cer": iso_cer,
        "isolated_lines_wer": iso_wer,
        "unsegmented_page_cer": unseg_cer,
        "unsegmented_page_wer": unseg_wer,
        "unsegmented_sec": unseg_sec,
        "segmented_lines_detected": len(seg_crops),
        "segmented_page_cer": seg_cer,
        "segmented_page_wer": seg_wer,
        "segmented_page_sec": seg_total_sec,
    }


if __name__ == "__main__":
    t_all = time.perf_counter()
    stage_a = evaluate_stage_a_printed_ocr()
    stage_b = evaluate_stage_b_mixed_pdf_rag()
    stage_c = evaluate_stage_c_trocr_feasibility()
    print(f"\nCompleted full Phase 3 Stages A-C evaluation in {time.perf_counter() - t_all:.2f}s.")
