"""Image validation, conversion, comparison, and safe output handling."""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_FORMATS_LABEL = "JPG, JPEG, PNG, WEBP"
MAX_IMAGE_PIXELS = 4096 * 4096 * 4  # Guard against decompression bombs


class ImageValidationError(ValueError):
    """Raised when an uploaded or referenced image fails validation."""


def validate_image_file(file_path: Union[str, Path]) -> Path:
    """Validate that a file exists, uses a supported extension, and decodes as an image.

    Args:
        file_path: Path to the candidate image file.

    Returns:
        Resolved Path to the validated file.

    Raises:
        ImageValidationError: If the file is missing, unsupported, empty, or unreadable.
    """
    if not file_path:
        raise ImageValidationError("No image file was provided.")

    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise ImageValidationError(f"Image file not found: {path.name}")

    if path.stat().st_size == 0:
        raise ImageValidationError(f"Image file '{path.name}' is empty (0 bytes).")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported image format '{ext or 'unknown'}'. "
            f"Supported formats are: {SUPPORTED_FORMATS_LABEL}."
        )

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ImageValidationError(
                    f"Image '{path.name}' has invalid dimensions ({width}x{height})."
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise ImageValidationError(
                    f"Image '{path.name}' ({width}x{height}) exceeds maximum allowed resolution."
                )
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            f"Unable to read '{path.name}' as a valid image: {exc}"
        ) from exc

    return path


def _pil_to_rgb_array(pil_img: Image.Image) -> np.ndarray:
    """Normalize any PIL Image (grayscale, palette, RGBA, CMYK) into RGB uint8 array."""
    pil_img = ImageOps.exif_transpose(pil_img)

    if pil_img.mode in ("RGBA", "LA") or (
        pil_img.mode == "P" and "transparency" in pil_img.info
    ):
        rgba = pil_img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(background, rgba)
        rgb = composited.convert("RGB")
    elif pil_img.mode != "RGB":
        rgb = pil_img.convert("RGB")
    else:
        rgb = pil_img

    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ImageValidationError("Decoded image must have 3 color channels (RGB).")
    return np.ascontiguousarray(arr)


def load_image_rgb(
    image_input: Union[str, Path, Image.Image, np.ndarray],
) -> np.ndarray:
    """Load and validate an image from a path, PIL Image, or NumPy array into RGB uint8.

    Args:
        image_input: File path, PIL Image, or NumPy array (H, W) or (H, W, C).

    Returns:
        Contiguous uint8 RGB NumPy array with shape (H, W, 3).

    Raises:
        ImageValidationError: If the input is None, unsupported, or invalid.
    """
    if image_input is None:
        raise ImageValidationError("Please upload an image before running restoration.")

    if isinstance(image_input, (str, Path)):
        valid_path = validate_image_file(image_input)
        try:
            with Image.open(valid_path) as img:
                return _pil_to_rgb_array(img)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError(f"Failed to decode image '{valid_path.name}': {exc}") from exc

    if isinstance(image_input, Image.Image):
        return _pil_to_rgb_array(image_input)

    if isinstance(image_input, np.ndarray):
        if image_input.size == 0:
            raise ImageValidationError("Provided image array is empty.")
        arr = image_input
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            pil_rgba = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
            return _pil_to_rgb_array(pil_rgba)
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ImageValidationError(
                f"Expected an RGB image with 3 channels, got shape {arr.shape}."
            )

        if np.issubdtype(arr.dtype, np.floating):
            max_val = float(np.nanmax(arr))
            scale = 255.0 if max_val <= 1.0 else 1.0
            arr = np.clip(np.nan_to_num(arr, nan=0.0) * scale, 0.0, 255.0).astype(np.uint8)
        elif arr.dtype == np.uint16:
            arr = np.clip(arr / 257.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        height, width = arr.shape[:2]
        if height <= 0 or width <= 0:
            raise ImageValidationError("Provided image has zero width or height.")
        if height * width > MAX_IMAGE_PIXELS:
            raise ImageValidationError("Provided image exceeds maximum allowed resolution.")
        return np.ascontiguousarray(arr)

    raise ImageValidationError(
        f"Unsupported image input type: {type(image_input).__name__}."
    )


def get_image_dimensions(image_rgb: np.ndarray) -> Tuple[int, int]:
    """Return (width, height) for an RGB image array."""
    if image_rgb is None or image_rgb.ndim < 2:
        raise ImageValidationError("Cannot read dimensions from an invalid image.")
    height, width = image_rgb.shape[:2]
    return int(width), int(height)


def format_dimensions(image_rgb: np.ndarray) -> str:
    """Format image dimensions as 'W × H px'."""
    width, height = get_image_dimensions(image_rgb)
    return f"{width} × {height} px"


def image_to_tensor(image_rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert an RGB uint8 HWC array to a float32 NCHW tensor in [0, 1]."""
    img_float = image_rgb.astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(img_float, (2, 0, 1))).unsqueeze(0)
    return tensor.to(device=device, dtype=torch.float32)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert a float NCHW or CHW tensor in [0, 1] back to an RGB uint8 HWC array."""
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    arr = tensor.detach().float().clamp(0.0, 1.0).cpu().numpy()
    arr = np.transpose(arr, (1, 2, 0))
    return np.ascontiguousarray(np.round(arr * 255.0).astype(np.uint8))


def create_side_by_side_comparison(
    original_rgb: np.ndarray,
    restored_rgb: np.ndarray,
    divider_width: int = 4,
    banner_height: int = 36,
) -> np.ndarray:
    """Create a labeled side-by-side RGB comparison image.

    If the restored image was upscaled (e.g., by Real-ESRGAN), the original preview is
    bicubic-resized to match the restored height solely for aligned visual comparison.
    """
    orig_h, orig_w = original_rgb.shape[:2]
    rest_h, rest_w = restored_rgb.shape[:2]

    if orig_h != rest_h:
        scale = rest_h / float(orig_h)
        target_w = max(1, int(round(orig_w * scale)))
        orig_panel = cv2.resize(
            original_rgb, (target_w, rest_h), interpolation=cv2.INTER_CUBIC
        )
    else:
        orig_panel = original_rgb

    panel_h = rest_h
    left_w = orig_panel.shape[1]
    right_w = rest_w
    total_w = left_w + divider_width + right_w
    total_h = banner_height + panel_h

    canvas = Image.new("RGB", (total_w, total_h), color=(24, 28, 36))
    canvas.paste(Image.fromarray(orig_panel), (0, banner_height))
    canvas.paste(Image.fromarray(restored_rgb), (left_w + divider_width, banner_height))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle(
        [(left_w, 0), (left_w + divider_width - 1, total_h)],
        fill=(71, 85, 105),
    )
    draw.text((12, 10), f"Original ({orig_w}×{orig_h})", fill=(226, 232, 240))
    draw.text(
        (left_w + divider_width + 12, 10),
        f"Restored ({rest_w}×{rest_h})",
        fill=(147, 197, 253),
    )
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))


def _sanitize_stem(filename: str) -> str:
    """Produce a filesystem-safe stem without directory traversal or unsafe characters."""
    raw_stem = Path(filename).stem if filename else "restored_photo"
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_stem).strip("_")
    return (cleaned or "restored_photo")[:64]


def generate_safe_output_path(
    output_dir: Union[str, Path],
    original_name: str,
    model_key: str,
    ext: str = ".png",
) -> Path:
    """Generate a unique, non-overwriting output file path inside output_dir."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    safe_stem = _sanitize_stem(original_name)
    safe_model = _sanitize_stem(model_key).lower()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_suffix = uuid.uuid4().hex[:6]
    normalized_ext = ext if ext.startswith(".") else f".{ext}"
    if normalized_ext.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        normalized_ext = ".png"

    candidate = out_root / f"{safe_stem}_{safe_model}_{timestamp}_{unique_suffix}{normalized_ext}"
    return candidate


def save_restored_image(
    image_rgb: np.ndarray,
    output_dir: Union[str, Path],
    original_name: str = "photo",
    model_key: str = "restored",
    ext: str = ".png",
) -> Path:
    """Save the restored RGB image safely without overwriting originals or prior runs."""
    out_path = generate_safe_output_path(
        output_dir=output_dir,
        original_name=original_name,
        model_key=model_key,
        ext=ext,
    )
    pil_img = Image.fromarray(image_rgb, mode="RGB")
    save_kwargs = {"quality": 95} if out_path.suffix.lower() in {".jpg", ".jpeg", ".webp"} else {}
    pil_img.save(out_path, **save_kwargs)
    return out_path
