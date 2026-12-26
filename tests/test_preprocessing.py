"""Unit tests for image validation, preprocessing, comparison, and safe saving."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from preprocessing.image_processing import (
    ImageValidationError,
    create_side_by_side_comparison,
    format_dimensions,
    generate_safe_output_path,
    image_to_tensor,
    load_image_rgb,
    save_restored_image,
    tensor_to_image,
    validate_image_file,
)


def _write_sample_image(path: Path, size=(64, 48), mode="RGB") -> Path:
    rng = np.random.default_rng(42)
    if mode == "L":
        arr = rng.integers(0, 255, size=(size[1], size[0]), dtype=np.uint8)
    elif mode == "RGBA":
        arr = rng.integers(0, 255, size=(size[1], size[0], 4), dtype=np.uint8)
    else:
        arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode=mode).save(path)
    return path


@pytest.mark.parametrize("ext", [".jpg", ".jpeg", ".png", ".webp"])
def test_supported_formats_load_cleanly(tmp_path: Path, ext: str) -> None:
    img_path = _write_sample_image(tmp_path / f"sample{ext}", size=(40, 30))
    validated = validate_image_file(img_path)
    assert validated == img_path

    rgb = load_image_rgb(img_path)
    assert rgb.shape == (30, 40, 3)
    assert rgb.dtype == np.uint8
    assert format_dimensions(rgb) == "40 × 30 px"


def test_grayscale_and_rgba_convert_to_rgb(tmp_path: Path) -> None:
    gray_path = _write_sample_image(tmp_path / "gray.png", size=(24, 16), mode="L")
    rgba_path = _write_sample_image(tmp_path / "rgba.png", size=(24, 16), mode="RGBA")

    gray_rgb = load_image_rgb(gray_path)
    rgba_rgb = load_image_rgb(rgba_path)

    assert gray_rgb.shape == (16, 24, 3)
    assert rgba_rgb.shape == (16, 24, 3)


def test_rejects_unsupported_missing_empty_and_corrupt_files(tmp_path: Path) -> None:
    with pytest.raises(ImageValidationError):
        load_image_rgb(None)

    with pytest.raises(ImageValidationError):
        validate_image_file(tmp_path / "does_not_exist.png")

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(ImageValidationError):
        validate_image_file(empty_file)

    unsupported = tmp_path / "photo.bmp"
    _write_sample_image(unsupported)
    with pytest.raises(ImageValidationError, match="Unsupported image format"):
        validate_image_file(unsupported)

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-real-jpeg")
    with pytest.raises(ImageValidationError):
        validate_image_file(corrupt)


def test_tensor_roundtrip_and_side_by_side_comparison() -> None:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
    tensor = image_to_tensor(img, device=torch.device("cpu"))
    assert tensor.shape == (1, 3, 32, 48)
    assert tensor.dtype == torch.float32
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0

    recovered = tensor_to_image(tensor)
    assert np.array_equal(img, recovered)

    upscaled = np.zeros((64, 96, 3), dtype=np.uint8)
    comp = create_side_by_side_comparison(img, upscaled)
    assert comp.ndim == 3 and comp.shape[2] == 3
    assert comp.shape[0] > 64
    assert comp.shape[1] > 96


def test_safe_output_path_never_overwrites(tmp_path: Path) -> None:
    orig = _write_sample_image(tmp_path / "family photo!!.png", size=(20, 20))
    orig_bytes = orig.read_bytes()
    rgb = load_image_rgb(orig)

    out_dir = tmp_path / "outputs"
    saved1 = save_restored_image(rgb, out_dir, original_name=orig.name, model_key="Restormer")
    saved2 = save_restored_image(rgb, out_dir, original_name=orig.name, model_key="Restormer")

    assert saved1.exists() and saved2.exists()
    assert saved1 != saved2
    assert saved1.parent == out_dir
    assert orig.read_bytes() == orig_bytes

    traversal = generate_safe_output_path(out_dir, "../../secret.png", "Real-ESRGAN")
    assert traversal.parent == out_dir
