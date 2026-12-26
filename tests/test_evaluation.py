"""Unit tests for PSNR and SSIM evaluation metrics and reference validation."""

import numpy as np
import pytest

from evaluation.metrics import (
    EvaluationResult,
    ReferenceValidationError,
    calculate_psnr,
    calculate_ssim,
    evaluate_restoration,
    format_metrics_summary,
    validate_reference_pair,
)


def test_psnr_and_ssim_identical_images() -> None:
    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, size=(48, 48, 3), dtype=np.uint8)

    assert np.isinf(calculate_psnr(img, img))
    assert calculate_ssim(img, img) == pytest.approx(1.0, abs=1e-6)

    res = evaluate_restoration(img, img)
    assert isinstance(res, EvaluationResult)
    assert res.width == 48 and res.height == 48
    assert "SSIM: 1.0000" in format_metrics_summary(res)


def test_psnr_and_ssim_degraded_image() -> None:
    rng = np.random.default_rng(99)
    ref = rng.integers(40, 215, size=(64, 64, 3), dtype=np.uint8)
    noise = rng.normal(0, 15, size=ref.shape)
    noisy = np.clip(ref.astype(np.float64) + noise, 0, 255).astype(np.uint8)

    psnr = calculate_psnr(noisy, ref)
    ssim = calculate_ssim(noisy, ref)

    assert 18.0 < psnr < 30.0
    assert 0.2 < ssim < 0.99


def test_reference_validation_blocks_missing_or_mismatched() -> None:
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    different_size = np.zeros((64, 64, 3), dtype=np.uint8)

    with pytest.raises(ReferenceValidationError):
        validate_reference_pair(img, None)

    with pytest.raises(ReferenceValidationError, match="does not match"):
        evaluate_restoration(img, different_size)

    assert "Not computed" in format_metrics_summary(None)
