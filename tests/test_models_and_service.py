"""Unit tests for Restormer, Real-ESRGAN, lazy caching, error handling, and service."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app.app import RestorationService
from models import (
    CheckpointMissingError,
    RRDBNet,
    RealESRGANRestorer,
    Restormer,
    RestormerRestorer,
)


def test_missing_checkpoints_raise_explicit_error_without_download(tmp_path: Path) -> None:
    missing_restormer = tmp_path / "real_denoising.pth"
    missing_esrgan = tmp_path / "RealESRGAN_x4plus.pth"

    restormer = RestormerRestorer(checkpoint_path=missing_restormer, device="cpu")
    esrgan = RealESRGANRestorer(checkpoint_path=missing_esrgan, device="cpu")

    sample = np.zeros((32, 32, 3), dtype=np.uint8)

    with pytest.raises(CheckpointMissingError, match="Automatic downloads are disabled"):
        restormer.restore(sample)
    assert not missing_restormer.exists()

    with pytest.raises(CheckpointMissingError, match="Automatic downloads are disabled"):
        esrgan.restore(sample)
    assert not missing_esrgan.exists()


def test_restormer_architecture_preserves_arbitrary_dimensions(tmp_path: Path) -> None:
    # Build tiny-state-dict-compatible official Restormer checkpoint in tmp_path
    net = Restormer()
    ckpt_path = tmp_path / "real_denoising.pth"
    torch.save({"params": net.state_dict()}, ckpt_path)

    restorer = RestormerRestorer(checkpoint_path=ckpt_path, device="cpu")
    # Odd non-multiple-of-8 size to verify reflect/replicate padding + unpadding
    sample = np.full((35, 29, 3), 120, dtype=np.uint8)

    first = restorer.restore(sample)
    assert first.restored_rgb.shape == (35, 29, 3)
    assert first.input_size == (29, 35)
    assert first.output_size == (29, 35)
    assert first.model_was_cached is False
    assert first.model_load_time_s > 0.0
    assert first.inference_time_s > 0.0

    # Second run must reuse cached instance (model_load_time_s == 0.0)
    second = restorer.restore(sample)
    assert second.model_was_cached is True
    assert second.model_load_time_s == 0.0
    assert second.inference_time_s > 0.0


def test_realesrgan_tiled_inference_and_configurable_outscale(tmp_path: Path) -> None:
    # Use small block count? RealESRGANRestorer uses official 23 blocks; save its state_dict
    net = RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32)
    ckpt_path = tmp_path / "RealESRGAN_x4plus.pth"
    torch.save({"params_ema": net.state_dict()}, ckpt_path)

    restorer = RealESRGANRestorer(checkpoint_path=ckpt_path, device="cpu", tile_size=16, tile_pad=4)
    sample = np.full((24, 20, 3), 100, dtype=np.uint8)

    res_4x = restorer.restore(sample, outscale=4.0, tile_size=16)
    assert res_4x.restored_rgb.shape == (96, 80, 3)
    assert res_4x.model_was_cached is False

    res_2x = restorer.restore(sample, outscale=2.0, tile_size=16)
    assert res_2x.restored_rgb.shape == (48, 40, 3)
    assert res_2x.model_was_cached is True
    assert res_2x.model_load_time_s == 0.0


def test_restoration_service_missing_checkpoint_and_end_to_end(tmp_path: Path) -> None:
    ckpts_dir = tmp_path / "checkpoints"
    ckpts_dir.mkdir()
    outputs_dir = tmp_path / "outputs"

    img_path = tmp_path / "old_photo.png"
    rng = np.random.default_rng(11)
    img_arr = rng.integers(0, 255, size=(24, 28, 3), dtype=np.uint8)
    Image.fromarray(img_arr, mode="RGB").save(img_path)

    service = RestorationService(checkpoints_dir=ckpts_dir, outputs_dir=outputs_dir)
    assert "Missing" in service.get_environment_status_markdown()

    # Missing checkpoint returns graceful failure without crashing
    fail_resp = service.run_restoration(img_path, model_name="Restormer")
    assert fail_resp.success is False
    assert "Checkpoint Missing" in fail_resp.status_message
    assert fail_resp.output_file is None

    # Now place a valid Restormer checkpoint and run with & without reference
    net = Restormer()
    torch.save({"params": net.state_dict()}, ckpts_dir / "real_denoising.pth")
    assert "Ready" in service.get_environment_status_markdown()

    ok_no_ref = service.run_restoration(img_path, model_name="Restormer")
    assert ok_no_ref.success is True
    assert ok_no_ref.restored_rgb is not None
    assert ok_no_ref.comparison_rgb is not None
    assert ok_no_ref.output_file is not None and Path(ok_no_ref.output_file).exists()
    assert "Not computed" in ok_no_ref.evaluation_markdown

    # Matching reference triggers PSNR/SSIM
    ok_with_ref = service.run_restoration(
        img_path, model_name="Restormer", reference_input=img_path
    )
    assert ok_with_ref.success is True
    assert "PSNR:" in ok_with_ref.evaluation_markdown
    assert "SSIM:" in ok_with_ref.evaluation_markdown

    # Mismatched reference skips metrics safely
    bad_ref_path = tmp_path / "unrelated_ref.png"
    Image.fromarray(np.zeros((40, 40, 3), dtype=np.uint8)).save(bad_ref_path)
    ok_bad_ref = service.run_restoration(
        img_path, model_name="Restormer", reference_input=bad_ref_path
    )
    assert ok_bad_ref.success is True
    assert "Evaluation skipped" in ok_bad_ref.evaluation_markdown
