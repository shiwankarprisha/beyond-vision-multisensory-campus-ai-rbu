"""CPU-compatible blur/exposure diagnostics and conservative frame enhancement for Beyond Vision.

Deliberately avoids heavy neural/GAN deblurring and FSRCNN super-resolution on CPU.
Measures edge sharpness (Laplacian variance, Tenengrad) separately from perceptual
fidelity (PSNR/SSIM in evaluations). Sharpening and CLAHE improve contrast and mild
defocus but cannot recover information destroyed by severe blur.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def score_frame_quality(
    bgr: np.ndarray,
    blur_threshold: float = 80.0,
    dark_threshold: float = 75.0,
    low_contrast_threshold: float = 38.0,
) -> dict[str, Any]:
    """Compute blur (Laplacian variance, Tenengrad) and luminance/contrast metrics."""
    import cv2

    if bgr is None or bgr.size == 0:
        raise ValueError("Input frame is empty or unreadable.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0].astype(np.float32)
    brightness_mean = float(np.mean(l_chan))
    contrast_std = float(np.std(l_chan))

    severe_cutoff = min(30.0, float(blur_threshold) * 0.4)
    is_severe_blur = lap_var < severe_cutoff
    is_blurry = lap_var < float(blur_threshold)
    is_dark = brightness_mean < float(dark_threshold)
    is_low_contrast = contrast_std < float(low_contrast_threshold)

    if is_severe_blur:
        quality_label = "Severe Blur"
    elif is_blurry:
        quality_label = "Blurry"
    elif is_dark or is_low_contrast:
        quality_label = "Dark / Low Contrast"
    else:
        quality_label = "Sharp"

    return {
        "laplacian_var": round(lap_var, 2),
        "tenengrad": round(tenengrad, 2),
        "brightness_mean": round(brightness_mean, 2),
        "contrast_std": round(contrast_std, 2),
        "is_blurry": is_blurry,
        "is_severe_blur": is_severe_blur,
        "is_dark": is_dark,
        "is_low_contrast": is_low_contrast,
        "quality_label": quality_label,
    }


def apply_lab_clahe(
    bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
) -> np.ndarray:
    """Enhance luminance contrast via CLAHE on the LAB L-channel without shifting hues."""
    import cv2

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile_grid, tile_grid))
    l_enh = clahe.apply(l_chan)
    merged = cv2.merge((l_enh, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_conservative_sharpen(
    bgr: np.ndarray,
    strength: float = 0.6,
) -> np.ndarray:
    """Apply edge-preserving bilateral pre-smoothing followed by bounded unsharp masking."""
    import cv2

    s = float(np.clip(strength, 0.0, 1.5))
    if s <= 0.0:
        return bgr.copy()

    # Gentle bilateral filter suppresses compression/sensor noise before unsharp boosting
    smooth = cv2.bilateralFilter(bgr, d=5, sigmaColor=25, sigmaSpace=25)
    blurred = cv2.GaussianBlur(smooth, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(smooth, 1.0 + s, blurred, -s, 0.0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def apply_mild_wiener_deblur(
    bgr: np.ndarray,
    kernel_size: int = 5,
    nsr: float = 0.04,
) -> np.ndarray:
    """Apply regularized 2D FFT Wiener deconvolution for mild blur with reflect padding."""
    k = max(3, int(kernel_size) | 1)
    pad = k * 2
    psf = np.zeros((k, k), dtype=np.float64)
    psf[k // 2, :] = 1.0 / float(k)

    out_channels = []
    for ch in range(bgr.shape[2]):
        plane = np.pad(bgr[:, :, ch].astype(np.float64), pad, mode="reflect")
        h, w = plane.shape
        psf_padded = np.zeros((h, w), dtype=np.float64)
        psf_padded[:k, :k] = psf
        psf_padded = np.roll(psf_padded, -(k // 2), axis=0)
        psf_padded = np.roll(psf_padded, -(k // 2), axis=1)

        H = np.fft.rfft2(psf_padded)
        G = np.fft.rfft2(plane)
        denom = (np.abs(H) ** 2) + float(nsr)
        F_hat = (np.conj(H) / denom) * G
        restored = np.fft.irfft2(F_hat, s=(h, w))
        cropped = restored[pad : h - pad, pad : w - pad]
        out_channels.append(np.clip(cropped, 0.0, 255.0).astype(np.uint8))

    return np.stack(out_channels, axis=2)


def enhance_frame(
    bgr: np.ndarray,
    enhance_mode: str = "auto",
    clahe: bool = True,
    sharpen_strength: float = 0.6,
    deblur_mild: bool = False,
    blur_threshold: float = 80.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Conditionally or always apply lightweight CPU clarity enhancements and return diagnostics."""
    quality_before = score_frame_quality(bgr, blur_threshold=blur_threshold)
    mode = (enhance_mode or "auto").strip().lower()
    severe_warning = bool(quality_before["is_severe_blur"])

    if mode == "off":
        return bgr.copy(), {
            "enhancement_applied": False,
            "skip_reason": "disabled",
            "operations": [],
            "quality_before": quality_before,
            "quality_after": quality_before,
            "severe_blur_warning": severe_warning,
        }

    needs_clahe = bool(clahe) and (
        mode == "always"
        or quality_before["is_dark"]
        or quality_before["is_low_contrast"]
        or quality_before["is_blurry"]
    )
    needs_deblur = bool(deblur_mild) and (
        mode == "always" or quality_before["is_blurry"]
    )
    needs_sharpen = float(sharpen_strength) > 0.0 and (
        mode == "always" or quality_before["is_blurry"]
    )

    if mode == "auto" and not (needs_clahe or needs_deblur or needs_sharpen):
        return bgr.copy(), {
            "enhancement_applied": False,
            "skip_reason": "already_sharp",
            "operations": [],
            "quality_before": quality_before,
            "quality_after": quality_before,
            "severe_blur_warning": severe_warning,
        }

    work = bgr.copy()
    ops: list[str] = []

    if needs_deblur:
        work = apply_mild_wiener_deblur(work, kernel_size=5, nsr=0.04)
        ops.append("wiener_deblur_mild")

    if needs_clahe:
        work = apply_lab_clahe(work, clip_limit=2.0, tile_grid=8)
        ops.append("lab_clahe")

    if needs_sharpen:
        work = apply_conservative_sharpen(work, strength=float(sharpen_strength))
        ops.append(f"unsharp_{round(float(sharpen_strength), 2)}")

    quality_after = score_frame_quality(work, blur_threshold=blur_threshold)
    return work, {
        "enhancement_applied": len(ops) > 0,
        "skip_reason": None if ops else "no_operations_enabled",
        "operations": ops,
        "quality_before": quality_before,
        "quality_after": quality_after,
        "severe_blur_warning": severe_warning,
    }


def compute_psnr(ref_bgr: np.ndarray, test_bgr: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB) between test image and sharp reference."""
    mse = float(np.mean((ref_bgr.astype(np.float64) - test_bgr.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return round(10.0 * float(np.log10((255.0 ** 2) / mse)), 2)


def compute_ssim(ref_bgr: np.ndarray, test_bgr: np.ndarray) -> float:
    """Mean luminance SSIM over Gaussian 11x11 window against sharp reference."""
    import cv2

    img1 = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    img2 = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return round(float(np.mean(ssim_map)), 4)
