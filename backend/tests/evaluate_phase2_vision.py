"""Phase 2 Evaluation: Blur Detection, Fidelity (PSNR/SSIM), and YOLOv11n Benchmark.

Separates:
1. Edge sharpness metrics (Laplacian variance, Tenengrad) — never treated alone as proof
   of genuine visual reconstruction.
2. Reference fidelity metrics (PSNR dB, SSIM, luminance/contrast) vs sharp originals under
   synthetic mild blur, severe blur, and darkening.
3. Downstream YOLOv11n (best.pt) object detection metrics (total detections, mean confidence,
   matched box recall @ IoU>=0.50 against sharp baseline).

Reads dataset images strictly read-only; writes temporary JSON summary only under
backend/runtime/phase2_eval_tmp/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import RUNTIME_DIR, VIDEO_MODULE_DIR  # noqa: E402
from app.services import vision_enhance_service as ves  # noqa: E402
from app.services import video_service  # noqa: E402

EVAL_OUT_DIR = RUNTIME_DIR / "phase2_eval_tmp"


def _motion_blur(bgr: np.ndarray, ksize: int = 11) -> np.ndarray:
    k = max(3, int(ksize) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0 / float(k)
    return cv2.filter2D(bgr, -1, kernel)


def _iou(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def _yolo_eval(model, images: list[np.ndarray], baseline_boxes: list[list[dict]], conf: float = 0.4) -> dict:
    total_dets = 0
    confs: list[float] = []
    matched = 0
    base_total = sum(len(b) for b in baseline_boxes)
    t0 = time.perf_counter()

    for idx, img in enumerate(images):
        res = model.predict(source=img, conf=conf, verbose=False)[0]
        dets = video_service._extract_detections(res, model.names)
        total_dets += len(dets)
        confs.extend(d["confidence"] for d in dets)

        used: set[int] = set()
        for b in baseline_boxes[idx]:
            for j, pred in enumerate(dets):
                if j in used or pred["label"] != b["label"]:
                    continue
                if _iou(b["bbox"], pred["bbox"]) >= 0.50:
                    matched += 1
                    used.add(j)
                    break

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0 / max(len(images), 1), 1)
    recall = round(matched / base_total, 4) if base_total else None
    return {
        "total_detections": total_dets,
        "mean_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
        "matched_baseline_recall_iou50": recall,
        "avg_inference_ms_per_image": elapsed_ms,
    }


def run_benchmark(max_images: int = 12) -> dict:
    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = VIDEO_MODULE_DIR / "dataset" / "images" / "test"
    candidates = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    # Filter to reasonably sharp reference frames (laplacian >= 80)
    sharp_refs: list[tuple[str, np.ndarray]] = []
    for p in candidates:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        q = ves.score_frame_quality(bgr, blur_threshold=80.0)
        if not q["is_blurry"] and not q["is_dark"]:
            sharp_refs.append((p.name, bgr))
            if len(sharp_refs) >= max_images:
                break

    if not sharp_refs:
        raise RuntimeError(f"No sharp reference images found in {img_dir}")

    model = video_service._get_yolo_model()

    # Collect baseline YOLO boxes on clean references
    baseline_boxes: list[list[dict]] = []
    for _, bgr in sharp_refs:
        res = model.predict(source=bgr, conf=0.4, verbose=False)[0]
        baseline_boxes.append(video_service._extract_detections(res, model.names))

    conditions = {
        "1_clean_sharp": lambda img: img.copy(),
        "2_mild_gaussian_k7": lambda img: cv2.GaussianBlur(img, (7, 7), 1.6),
        "3_mild_motion_k11": lambda img: _motion_blur(img, 11),
        "4_dark_underexposed": lambda img: np.clip(img.astype(np.float32) * 0.30, 0, 255).astype(np.uint8),
        "5_severe_gaussian_k15": lambda img: cv2.GaussianBlur(img, (15, 15), 4.5),
    }

    summary: dict = {"sample_count": len(sharp_refs), "baseline_yolo_boxes": sum(len(b) for b in baseline_boxes), "conditions": {}}

    for cond_name, degrade_fn in conditions.items():
        degraded_imgs = [degrade_fn(img) for _, img in sharp_refs]

        # Raw degraded quality + YOLO
        raw_q = [ves.score_frame_quality(d) for d in degraded_imgs]
        raw_psnr = [ves.compute_psnr(ref, d) for (_, ref), d in zip(sharp_refs, degraded_imgs)]
        raw_ssim = [ves.compute_ssim(ref, d) for (_, ref), d in zip(sharp_refs, degraded_imgs)]
        raw_yolo = _yolo_eval(model, degraded_imgs, baseline_boxes)

        # Phase 2 auto-enhanced quality + YOLO
        t_e0 = time.perf_counter()
        enh_results = [
            ves.enhance_frame(d, enhance_mode="auto", clahe=True, sharpen_strength=0.6, deblur_mild=False)
            for d in degraded_imgs
        ]
        enh_ms = round((time.perf_counter() - t_e0) * 1000.0 / len(degraded_imgs), 2)
        enh_imgs = [e[0] for e in enh_results]
        enh_diags = [e[1] for e in enh_results]

        enh_psnr = [ves.compute_psnr(ref, e) for (_, ref), e in zip(sharp_refs, enh_imgs)]
        enh_ssim = [ves.compute_ssim(ref, e) for (_, ref), e in zip(sharp_refs, enh_imgs)]
        enh_yolo = _yolo_eval(model, enh_imgs, baseline_boxes)

        # Also test mild Wiener deblur on motion-blur condition
        wiener_summary = None
        if "motion" in cond_name:
            w_res = [
                ves.enhance_frame(d, enhance_mode="auto", clahe=True, sharpen_strength=0.5, deblur_mild=True)
                for d in degraded_imgs
            ]
            w_imgs = [x[0] for x in w_res]
            wiener_summary = {
                "psnr_db": round(float(np.mean([ves.compute_psnr(ref, w) for (_, ref), w in zip(sharp_refs, w_imgs)])), 2),
                "ssim": round(float(np.mean([ves.compute_ssim(ref, w) for (_, ref), w in zip(sharp_refs, w_imgs)])), 4),
                "yolo": _yolo_eval(model, w_imgs, baseline_boxes),
            }

        n = len(sharp_refs)
        summary["conditions"][cond_name] = {
            "blur_detector_flagged_blurry": sum(1 for q in raw_q if q["is_blurry"]),
            "blur_detector_flagged_severe": sum(1 for q in raw_q if q["is_severe_blur"]),
            "enh_applied_count": sum(1 for dg in enh_diags if dg["enhancement_applied"]),
            "avg_enhance_ms_per_image": enh_ms,
            "raw_metrics": {
                "avg_laplacian_var": round(sum(q["laplacian_var"] for q in raw_q) / n, 2),
                "avg_tenengrad": round(sum(q["tenengrad"] for q in raw_q) / n, 2),
                "avg_brightness_L": round(sum(q["brightness_mean"] for q in raw_q) / n, 2),
                "avg_psnr_db": round(sum(raw_psnr) / n, 2),
                "avg_ssim": round(sum(raw_ssim) / n, 4),
                "yolo": raw_yolo,
            },
            "enhanced_auto_metrics": {
                "avg_laplacian_var": round(sum(dg["quality_after"]["laplacian_var"] for dg in enh_diags) / n, 2),
                "avg_tenengrad": round(sum(dg["quality_after"]["tenengrad"] for dg in enh_diags) / n, 2),
                "avg_brightness_L": round(sum(dg["quality_after"]["brightness_mean"] for dg in enh_diags) / n, 2),
                "avg_psnr_db": round(sum(enh_psnr) / n, 2),
                "avg_ssim": round(sum(enh_ssim) / n, 4),
                "yolo": enh_yolo,
            },
            "wiener_deblur_variant": wiener_summary,
        }

    out_path = EVAL_OUT_DIR / "phase2_eval_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_benchmark(max_images=12)
