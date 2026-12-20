"""Stage A Printed OCR & Document Preprocessing service for Beyond Vision.

Reuses Phase 2 image quality & enhancement utilities (vision_enhance_service)
to avoid duplicating CLAHE, Laplacian/Tenengrad blur scoring, or sharpening.
Supports printed OCR via RapidOCR (CPU ONNX) for scanned PDF pages and images.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.services import vision_enhance_service

_OCR_LOCK = threading.Lock()
_OCR_CACHE: dict[str, Any] = {}

CONFIDENCE_WARNING_THRESHOLD = 0.65
PRINTED_OCR_MIN_NATIVE_CHARS = 50


def is_rapidocr_available() -> bool:
    return importlib.util.find_spec("rapidocr_onnxruntime") is not None


def _get_rapidocr():
    if not is_rapidocr_available():
        raise RuntimeError(
            "Printed OCR requires 'rapidocr-onnxruntime'. Install it to process scanned documents."
        )
    with _OCR_LOCK:
        if "printed" not in _OCR_CACHE:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_CACHE["printed"] = RapidOCR()
        return _OCR_CACHE["printed"]


def _deskew_document_bgr(bgr: np.ndarray, max_angle_deg: float = 8.0) -> tuple[np.ndarray, float]:
    """Deskew scanned text images within +/-max_angle_deg by maximizing horizontal text-row projection variance."""
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    small = cv2.resize(gray, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)

    # Adaptive threshold isolates dark ink regardless of uneven page illumination
    bw = cv2.adaptiveThreshold(
        small,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        12,
    )
    if int(np.count_nonzero(bw)) < 80:
        return bgr, 0.0

    # Connect nearby glyphs along text lines for clean row-projection peaks
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 2))
    ink = cv2.dilate(bw, kern, iterations=1)
    sh, sw = ink.shape[:2]
    scenter = (sw / 2.0, sh / 2.0)

    def _proj_score(ang: float) -> float:
        if ang == 0.0:
            rot = ink
        else:
            m = cv2.getRotationMatrix2D(scenter, ang, 1.0)
            rot = cv2.warpAffine(ink, m, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        row_sums = rot.sum(axis=1, dtype=np.float64)
        return float(np.var(row_sums))

    base_score = _proj_score(0.0)
    best_angle = 0.0
    best_score = base_score
    for cand in np.arange(-max_angle_deg, max_angle_deg + 0.01, 0.5):
        ang = float(round(cand, 2))
        sc = _proj_score(ang)
        if sc > best_score:
            best_score = sc
            best_angle = ang

    # Require meaningful projection gain so already-straight pages stay untouched
    if abs(best_angle) < 0.6 or best_score <= base_score * 1.08:
        return bgr, 0.0

    # Fine 0.2deg polish around best coarse angle
    for delta in (-0.4, -0.2, 0.2, 0.4):
        ang = float(round(best_angle + delta, 2))
        if abs(ang) <= max_angle_deg:
            sc = _proj_score(ang)
            if sc > best_score:
                best_score = sc
                best_angle = ang

    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    rotated = cv2.warpAffine(
        bgr,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, round(best_angle, 2)


def _flatten_illumination(bgr: np.ndarray) -> np.ndarray:
    """Normalize uneven shadows across page photos using division against large Gaussian background."""
    import cv2

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    bg = cv2.GaussianBlur(l_chan, (0, 0), sigmaX=35, sigmaY=35)
    norm_l = np.clip((l_chan.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 220.0, 0, 255).astype(
        np.uint8
    )
    merged = cv2.merge((norm_l, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_document_image(
    bgr: np.ndarray,
    enhance: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Score blur/exposure via Phase 2 utilities and apply document-safe normalization."""
    quality_before = vision_enhance_service.score_frame_quality(bgr, blur_threshold=80.0)
    if not enhance:
        return bgr.copy(), {
            "enhancement_applied": False,
            "operations": [],
            "skew_deg": 0.0,
            "quality_before": quality_before,
            "quality_after": quality_before,
        }

    ops: list[str] = []
    work, skew_deg = _deskew_document_bgr(bgr)
    if abs(skew_deg) >= 0.6:
        ops.append(f"deskew_{skew_deg}deg")

    if quality_before["is_dark"] or quality_before["is_low_contrast"]:
        work = _flatten_illumination(work)
        ops.append("illumination_norm")

    if quality_before["is_blurry"] and not quality_before["is_severe_blur"]:
        work = vision_enhance_service.apply_conservative_sharpen(work, strength=0.45)
        ops.append("unsharp_0.45")

    quality_after = (
        vision_enhance_service.score_frame_quality(work, blur_threshold=80.0)
        if ops
        else quality_before
    )
    return work, {
        "enhancement_applied": len(ops) > 0,
        "operations": ops,
        "skew_deg": skew_deg,
        "quality_before": quality_before,
        "quality_after": quality_after,
    }


def _sort_ocr_lines_reading_order(raw_items: list[Any]) -> list[dict[str, Any]]:
    """Sort RapidOCR [box, text, score] items top-to-bottom, grouping words on the same text row."""
    entries: list[dict[str, Any]] = []
    for item in raw_items or []:
        if not item or len(item) < 3:
            continue
        box, txt, conf = item[0], str(item[1] or "").strip(), float(item[2])
        if not txt:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        y_top, y_bot = min(ys), max(ys)
        x_left, x_right = min(xs), max(xs)
        entries.append(
            {
                "text": txt,
                "confidence": conf,
                "x_left": x_left,
                "x_right": x_right,
                "y_mid": 0.5 * (y_top + y_bot),
                "height": max(y_bot - y_top, 8.0),
                "box": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in box],
            }
        )

    if not entries:
        return []

    entries.sort(key=lambda e: (e["y_mid"], e["x_left"]))
    rows: list[list[dict[str, Any]]] = []
    for e in entries:
        placed = False
        for row in rows:
            ref_y = float(np.mean([r["y_mid"] for r in row]))
            ref_h = float(np.mean([r["height"] for r in row]))
            if abs(e["y_mid"] - ref_y) <= max(e["height"], ref_h) * 0.55:
                row.append(e)
                placed = True
                break
        if not placed:
            rows.append([e])

    merged_lines: list[dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda r: r["x_left"])
        merged_text = " ".join(r["text"] for r in row)
        avg_conf = round(float(np.mean([r["confidence"] for r in row])), 4)
        merged_lines.append({"text": merged_text, "confidence": avg_conf})
    return merged_lines


def run_printed_ocr_on_bgr(
    bgr: np.ndarray,
    enhance: bool = True,
    conf_threshold: float = CONFIDENCE_WARNING_THRESHOLD,
) -> dict[str, Any]:
    """Run RapidOCR on a single document/page image and return text, confidence, and warnings."""
    t0 = time.perf_counter()
    proc_bgr, prep_diag = preprocess_document_image(bgr, enhance=enhance)
    ocr = _get_rapidocr()
    raw_res, _ = ocr(proc_bgr)
    lines = _sort_ocr_lines_reading_order(raw_res or [])
    elapsed = round(time.perf_counter() - t0, 3)

    text = "\n".join(ln["text"] for ln in lines).strip()
    confs = [float(ln["confidence"]) for ln in lines]
    mean_conf = round(float(np.mean(confs)), 4) if confs else 0.0
    low_conf_lines = sum(1 for c in confs if c < conf_threshold)

    warnings: list[str] = []
    if prep_diag["quality_before"]["is_severe_blur"]:
        warnings.append(
            f"Severe blur detected (Laplacian={prep_diag['quality_before']['laplacian_var']}). Review OCR carefully."
        )
    if not lines:
        warnings.append("No readable printed text detected on this page.")
    elif mean_conf < conf_threshold:
        warnings.append(
            f"Low OCR confidence ({mean_conf:.2f} < {conf_threshold:.2f}). Manual review recommended before indexing."
        )
    elif low_conf_lines > 0:
        warnings.append(
            f"{low_conf_lines} line(s) fell below confidence threshold ({conf_threshold:.2f})."
        )

    return {
        "text": text,
        "line_count": len(lines),
        "word_count": len(text.split()),
        "char_count": len(text),
        "mean_confidence": mean_conf,
        "low_confidence_lines": low_conf_lines,
        "uncertainty_warning": len(warnings) > 0,
        "warnings": warnings,
        "latency_sec": elapsed,
        "preprocessing": prep_diag,
    }


def _extract_native_pdf_pages(doc) -> list[dict[str, Any]]:
    """Inspect each PDF page via PyMuPDF and preserve tables where present."""
    pages_raw: list[dict[str, Any]] = []
    for idx, page in enumerate(doc):
        page_num = idx + 1
        txt = (page.get_text("text") or "").strip()
        image_count = len(page.get_images(full=True))

        tables_md: list[str] = []
        if txt:
            try:
                from BeyondVision_Text_Trained_loader import _table_to_markdown  # noqa: F401
            except Exception:
                pass
            try:
                finder = page.find_tables()
                for tbl in finder.tables:
                    rows = tbl.extract() or []
                    cleaned = [[" ".join(str(c or "").split()) for c in r] for r in rows]
                    cleaned = [r for r in cleaned if any(r)]
                    if len(cleaned) >= 2:
                        cols = max(len(r) for r in cleaned)
                        padded = [r + [""] * (cols - len(r)) for r in cleaned]
                        hdr = "| " + " | ".join(padded[0]) + " |"
                        sep = "| " + " | ".join("---" for _ in range(cols)) + " |"
                        body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
                        tables_md.append("\n".join([hdr, sep, *body]))
            except Exception:
                pass

        combined = txt
        if tables_md:
            combined = (txt + "\n\n" + "\n\n".join(tables_md)).strip()

        pages_raw.append(
            {
                "page_number": page_num,
                "native_text": combined,
                "native_chars": len(txt),
                "image_count": image_count,
                "table_count": len(tables_md),
            }
        )
    return pages_raw


def extract_pages_with_ocr(
    path: Path,
    ocr_mode: str = "auto",
    enhance_ocr: bool = True,
    dpi: int = 200,
) -> dict[str, Any]:
    """Extract per-page text from PDF/DOCX/TXT/CSV/PNG/JPG preserving native text and using RapidOCR on scanned pages."""
    import cv2
    import pymupdf

    mode = (ocr_mode or "auto").strip().lower()
    ext = path.suffix.lower()
    doc_name = path.stem.replace("_", " ")

    pages_out: list[dict[str, Any]] = []
    ocr_pages_count = 0
    native_pages_count = 0

    if ext in {".png", ".jpg", ".jpeg"}:
        if mode == "off":
            raise ValueError("Image files require OCR enabled (ocr_mode != 'off').")
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"Unable to decode image '{path.name}'.")
        res = run_printed_ocr_on_bgr(bgr, enhance=enhance_ocr)
        ocr_pages_count = 1
        pages_out.append(
            {
                "page_number": 1,
                "text": res["text"],
                "extraction_source": "rapidocr_printed",
                "mean_confidence": res["mean_confidence"],
                "line_count": res["line_count"],
                "word_count": res["word_count"],
                "uncertainty_warning": res["uncertainty_warning"],
                "warnings": res["warnings"],
                "preprocessing": res["preprocessing"],
            }
        )

    elif ext == ".pdf":
        text_mod_dir = Path(__file__).resolve().parents[3] / "BeyondVision_Text_Trained" / "02_Source_Code" / "Text_Module"
        if str(text_mod_dir) not in sys.path:
            sys.path.insert(0, str(text_mod_dir))
        from pdf_extraction import rasterize_pdf_page

        doc = pymupdf.open(path)
        try:
            raw_pages = _extract_native_pdf_pages(doc)
            for idx, rp in enumerate(raw_pages):
                pg_num = rp["page_number"]
                native_txt = rp["native_text"]
                needs_ocr = (
                    mode == "printed_force"
                    or (mode in ("auto", "printed") and rp["native_chars"] < PRINTED_OCR_MIN_NATIVE_CHARS)
                )
                if needs_ocr and mode != "off":
                    bgr = rasterize_pdf_page(doc[idx], dpi=dpi)
                    res = run_printed_ocr_on_bgr(bgr, enhance=enhance_ocr)
                    ocr_pages_count += 1
                    # Prefer OCR text unless OCR found nothing and sparse native chars existed
                    final_txt = res["text"] or native_txt
                    pages_out.append(
                        {
                            "page_number": pg_num,
                            "text": final_txt,
                            "extraction_source": "rapidocr_printed",
                            "mean_confidence": res["mean_confidence"],
                            "line_count": res["line_count"],
                            "word_count": len(final_txt.split()),
                            "uncertainty_warning": res["uncertainty_warning"],
                            "warnings": res["warnings"],
                            "preprocessing": res["preprocessing"],
                        }
                    )
                elif native_txt:
                    native_pages_count += 1
                    pages_out.append(
                        {
                            "page_number": pg_num,
                            "text": native_txt,
                            "extraction_source": "native_pdf",
                            "mean_confidence": 1.0,
                            "line_count": len(native_txt.splitlines()),
                            "word_count": len(native_txt.split()),
                            "uncertainty_warning": False,
                            "warnings": [],
                            "preprocessing": None,
                        }
                    )
        finally:
            doc.close()

    elif ext == ".docx":
        import docx

        d = docx.Document(str(path))
        txt = "\n\n".join(p.text.strip() for p in d.paragraphs if p.text.strip())
        if txt:
            native_pages_count = 1
            pages_out.append(
                {
                    "page_number": 1,
                    "text": txt,
                    "extraction_source": "native_docx",
                    "mean_confidence": 1.0,
                    "line_count": len(txt.splitlines()),
                    "word_count": len(txt.split()),
                    "uncertainty_warning": False,
                    "warnings": [],
                    "preprocessing": None,
                }
            )
    else:
        txt = path.read_text(encoding="utf-8", errors="ignore").strip()
        if txt:
            native_pages_count = 1
            pages_out.append(
                {
                    "page_number": 1,
                    "text": txt,
                    "extraction_source": "native_text",
                    "mean_confidence": 1.0,
                    "line_count": len(txt.splitlines()),
                    "word_count": len(txt.split()),
                    "uncertainty_warning": False,
                    "warnings": [],
                    "preprocessing": None,
                }
            )

    all_warnings: list[str] = []
    for p in pages_out:
        for w in p.get("warnings", []):
            all_warnings.append(f"Page {p['page_number']}: {w}")

    confs = [float(p["mean_confidence"]) for p in pages_out if p.get("mean_confidence") is not None]
    overall_conf = round(float(np.mean(confs)), 4) if confs else 0.0

    return {
        "document_name": doc_name,
        "file_name": path.name,
        "ocr_mode": mode,
        "page_count": len(pages_out),
        "native_pages_count": native_pages_count,
        "ocr_pages_count": ocr_pages_count,
        "mean_confidence": overall_conf,
        "uncertainty_warning": len(all_warnings) > 0,
        "warnings": all_warnings,
        "pages": pages_out,
    }
