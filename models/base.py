"""Shared model infrastructure: device detection, checkpoint validation, lazy caching, and timing."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"


class ModelError(RuntimeError):
    """Base exception for model loading and inference errors."""


class CheckpointMissingError(ModelError, FileNotFoundError):
    """Raised when a required local checkpoint file is missing."""


class ModelLoadError(ModelError):
    """Raised when a checkpoint exists but fails to load into the architecture."""


class InferenceMemoryError(ModelError):
    """Raised when model inference fails due to GPU or system memory exhaustion."""


@dataclass(frozen=True)
class RestorationResult:
    """Output bundle from a single restoration run with strict timing separation."""

    restored_rgb: np.ndarray
    model_name: str
    checkpoint_name: str
    device_used: str
    input_size: Tuple[int, int]  # (width, height)
    output_size: Tuple[int, int]  # (width, height)
    model_load_time_s: float
    inference_time_s: float
    model_was_cached: bool


def detect_device(preferred: str = "auto") -> Tuple[torch.device, str]:
    """Detect available PyTorch execution device and provide a human-readable summary.

    Args:
        preferred: 'auto', 'cuda', or 'cpu'.

    Returns:
        Tuple of (torch.device, description string).
    """
    choice = (preferred or "auto").strip().lower()
    cuda_available = torch.cuda.is_available()

    if choice == "cuda":
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            return torch.device("cuda"), f"CUDA ({gpu_name})"
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu"), "CPU (CUDA unavailable; fallback active)"

    if choice == "cpu":
        return torch.device("cpu"), "CPU (selected)"

    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        return torch.device("cuda"), f"CUDA ({gpu_name})"
    return torch.device("cpu"), "CPU"


def validate_checkpoint_path(checkpoint_path: Path, model_label: str) -> Path:
    """Verify that a local checkpoint exists and is non-empty without downloading anything."""
    path = Path(checkpoint_path)
    if not path.exists() or not path.is_file():
        raise CheckpointMissingError(
            f"{model_label} checkpoint not found at '{path}'. "
            f"Please download the pretrained weights manually and place '{path.name}' "
            f"inside the '{path.parent}' directory. Automatic downloads are disabled."
        )
    if path.stat().st_size == 0:
        raise ModelLoadError(
            f"{model_label} checkpoint at '{path}' is empty (0 bytes)."
        )
    return path


def load_checkpoint_state_dict(checkpoint_path: Path) -> Dict[str, Any]:
    """Load a PyTorch checkpoint file safely onto CPU and extract its state dict."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        # Some legacy checkpoints include non-tensor metadata dicts; retry on local trusted file.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict):
        for key in ("params_ema", "params", "state_dict", "model_state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state_dict = checkpoint[key]
                break
        else:
            state_dict = checkpoint
    else:
        raise ModelLoadError(
            f"Unexpected checkpoint format in '{checkpoint_path.name}': "
            f"expected dict/state_dict, got {type(checkpoint).__name__}."
        )

    cleaned: Dict[str, Any] = {}
    for key, val in state_dict.items():
        new_key = key[7:] if key.startswith("module.") else key
        cleaned[new_key] = val
    return cleaned


def is_oom_error(exc: BaseException) -> bool:
    """Identify CUDA or host memory exhaustion exceptions."""
    if isinstance(exc, MemoryError):
        return True
    if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(
        exc, torch.cuda.OutOfMemoryError
    ):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


class BaseRestorer(ABC):
    """Abstract base class providing lazy loading, instance reuse, and safe inference."""

    model_label: str = "BaseModel"
    default_checkpoint_filename: str = ""

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        device: str = "auto",
    ) -> None:
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else DEFAULT_CHECKPOINTS_DIR / self.default_checkpoint_filename
        )
        self.preferred_device = device
        self.device, self.device_description = detect_device(device)
        self._model: Optional[torch.nn.Module] = None
        self._loaded_checkpoint_path: Optional[Path] = None
        self._loaded_device: Optional[torch.device] = None

    @property
    def is_loaded(self) -> bool:
        """Return True if the model weights are currently loaded in memory."""
        return self._model is not None

    def checkpoint_exists(self) -> bool:
        """Return True if the expected local checkpoint file is present and non-empty."""
        return (
            self.checkpoint_path.exists()
            and self.checkpoint_path.is_file()
            and self.checkpoint_path.stat().st_size > 0
        )

    def unload(self) -> None:
        """Release cached model weights from memory."""
        self._model = None
        self._loaded_checkpoint_path = None
        self._loaded_device = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @abstractmethod
    def _build_network(self) -> torch.nn.Module:
        """Instantiate the exact model architecture."""

    def ensure_loaded(self) -> Tuple[float, bool]:
        """Lazily load and cache the model weights if not already loaded.

        Returns:
            Tuple of (load_time_seconds, was_cached).
        """
        if (
            self._model is not None
            and self._loaded_checkpoint_path == self.checkpoint_path
            and self._loaded_device == self.device
        ):
            return 0.0, True

        valid_path = validate_checkpoint_path(self.checkpoint_path, self.model_label)
        t_start = time.perf_counter()
        try:
            network = self._build_network()
            state_dict = load_checkpoint_state_dict(valid_path)
            network.load_state_dict(state_dict, strict=True)
            network.eval()
            network = network.to(self.device)
        except ModelError:
            raise
        except Exception as exc:
            if is_oom_error(exc):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise InferenceMemoryError(
                    f"Insufficient memory while loading {self.model_label} on {self.device_description}."
                ) from exc
            raise ModelLoadError(
                f"Failed to load {self.model_label} weights from '{valid_path.name}': {exc}"
            ) from exc

        load_time = time.perf_counter() - t_start
        self._model = network
        self._loaded_checkpoint_path = self.checkpoint_path
        self._loaded_device = self.device
        return load_time, False

    @staticmethod
    def _sync_device(device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    @abstractmethod
    def _run_inference(self, image_rgb: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Execute forward inference on an RGB uint8 image and return RGB uint8 output."""

    def restore(self, image_rgb: np.ndarray, **kwargs: Any) -> RestorationResult:
        """Run full restoration pipeline with separated load and inference timings."""
        if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Input image must be a valid RGB array with shape (H, W, 3).")

        load_time_s, was_cached = self.ensure_loaded()
        in_h, in_w = image_rgb.shape[:2]

        self._sync_device(self.device)
        t_inf_start = time.perf_counter()
        try:
            restored_rgb = self._run_inference(image_rgb, **kwargs)
        except ModelError:
            raise
        except Exception as exc:
            if is_oom_error(exc):
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise InferenceMemoryError(
                    f"{self.model_label} ran out of memory on {self.device_description}. "
                    "Try enabling or reducing tile size, using a smaller image, or switching to CPU."
                ) from exc
            raise ModelError(f"{self.model_label} inference failed: {exc}") from exc
        self._sync_device(self.device)
        inference_time_s = time.perf_counter() - t_inf_start

        out_h, out_w = restored_rgb.shape[:2]
        return RestorationResult(
            restored_rgb=restored_rgb,
            model_name=self.model_label,
            checkpoint_name=self.checkpoint_path.name,
            device_used=self.device_description,
            input_size=(int(in_w), int(in_h)),
            output_size=(int(out_w), int(out_h)),
            model_load_time_s=load_time_s,
            inference_time_s=inference_time_s,
            model_was_cached=was_cached,
        )
