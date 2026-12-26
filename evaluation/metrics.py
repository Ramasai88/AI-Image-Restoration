"""Reusable PSNR and SSIM evaluation utilities.

Metrics are computed strictly when a clean, dimension-matched reference image is supplied.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


class ReferenceValidationError(ValueError):
    """Raised when PSNR/SSIM evaluation is requested without a valid matching reference."""


@dataclass(frozen=True)
class EvaluationResult:
    """Container for full-reference image quality metrics."""

    psnr_db: float
    ssim: float
    width: int
    height: int


def validate_reference_pair(
    restored_rgb: Optional[np.ndarray],
    reference_rgb: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate that restored and reference images exist and share exact dimensions.

    Prevents computing PSNR or SSIM against missing or dimension-mismatched references.
    """
    if restored_rgb is None:
        raise ReferenceValidationError("Restored image is required for evaluation.")
    if reference_rgb is None:
        raise ReferenceValidationError(
            "Clean reference image is required to compute PSNR and SSIM."
        )

    if restored_rgb.ndim not in (2, 3) or reference_rgb.ndim not in (2, 3):
        raise ReferenceValidationError(
            "Images must be 2D grayscale or 3D RGB arrays for evaluation."
        )

    if restored_rgb.shape != reference_rgb.shape:
        raise ReferenceValidationError(
            f"Reference image shape {reference_rgb.shape} does not match restored image "
            f"shape {restored_rgb.shape}. PSNR and SSIM are only computed when the clean "
            "reference matches the restored image dimensions."
        )

    return restored_rgb, reference_rgb


def calculate_psnr(
    restored: np.ndarray,
    reference: np.ndarray,
    data_range: float = 255.0,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR) in dB between two matched images."""
    restored_arr, reference_arr = validate_reference_pair(restored, reference)
    diff = restored_arr.astype(np.float64) - reference_arr.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def _ssim_single_channel(
    img1: np.ndarray,
    img2: np.ndarray,
    data_range: float = 255.0,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
) -> float:
    """Compute Wang et al. (2004) SSIM on a single 2D channel using an 11x11 Gaussian window."""
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2
    truncate = 3.5  # With sigma=1.5, radius=int(3.5*1.5 + 0.5)=5 -> 11x11 kernel

    x = img1.astype(np.float64)
    y = img2.astype(np.float64)

    mu_x = gaussian_filter(x, sigma=sigma, truncate=truncate, mode="reflect")
    mu_y = gaussian_filter(y, sigma=sigma, truncate=truncate, mode="reflect")

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = gaussian_filter(x * x, sigma=sigma, truncate=truncate, mode="reflect") - mu_x_sq
    sigma_y_sq = gaussian_filter(y * y, sigma=sigma, truncate=truncate, mode="reflect") - mu_y_sq
    sigma_xy = gaussian_filter(x * y, sigma=sigma, truncate=truncate, mode="reflect") - mu_xy

    # Guard tiny negative variances from floating-point rounding
    sigma_x_sq = np.maximum(sigma_x_sq, 0.0)
    sigma_y_sq = np.maximum(sigma_y_sq, 0.0)

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = numerator / denominator

    # Match standard border cropping (pad=5) when image is large enough
    pad = 5
    if ssim_map.shape[0] > 2 * pad and ssim_map.shape[1] > 2 * pad:
        ssim_map = ssim_map[pad:-pad, pad:-pad]

    return float(np.mean(ssim_map))


def calculate_ssim(
    restored: np.ndarray,
    reference: np.ndarray,
    data_range: float = 255.0,
) -> float:
    """Compute mean Structural Similarity Index (SSIM) across channels."""
    restored_arr, reference_arr = validate_reference_pair(restored, reference)

    if restored_arr.ndim == 2:
        return _ssim_single_channel(restored_arr, reference_arr, data_range=data_range)

    channels = restored_arr.shape[2]
    scores = [
        _ssim_single_channel(
            restored_arr[:, :, idx],
            reference_arr[:, :, idx],
            data_range=data_range,
        )
        for idx in range(channels)
    ]
    return float(np.mean(scores))


def evaluate_restoration(
    restored_rgb: np.ndarray,
    reference_rgb: Optional[np.ndarray],
) -> EvaluationResult:
    """Validate reference compatibility and compute PSNR and SSIM."""
    restored_arr, reference_arr = validate_reference_pair(restored_rgb, reference_rgb)
    height, width = restored_arr.shape[:2]
    psnr_val = calculate_psnr(restored_arr, reference_arr, data_range=255.0)
    ssim_val = calculate_ssim(restored_arr, reference_arr, data_range=255.0)
    return EvaluationResult(
        psnr_db=psnr_val,
        ssim=ssim_val,
        width=int(width),
        height=int(height),
    )


def format_metrics_summary(result: Optional[EvaluationResult]) -> str:
    """Format evaluation metrics for UI display, or explain when unavailable."""
    if result is None:
        return (
            "Not computed — supply a clean reference image with matching dimensions "
            "to calculate PSNR and SSIM."
        )
    psnr_str = "∞ dB (identical)" if np.isinf(result.psnr_db) else f"{result.psnr_db:.4f} dB"
    return f"PSNR: {psnr_str} | SSIM: {result.ssim:.4f} (at {result.width} × {result.height} px)"
