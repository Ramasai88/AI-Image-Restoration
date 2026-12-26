"""Real-ESRGAN (RRDBNet x4plus) architecture and tiled super-resolution wrapper."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import BaseRestorer
from preprocessing.image_processing import image_to_tensor, tensor_to_image


class ResidualDenseBlock(nn.Module):
    """Residual Dense Block used inside RRDB."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, num_feat: int, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """RRDBNet architecture matching `RealESRGAN_x4plus.pth`."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 4,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ) -> None:
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(
            *[RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch) for _ in range(num_block)]
        )
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = x
        if self.scale == 2:
            feat = F.pixel_unshuffle(feat, downscale_factor=2)
        elif self.scale == 1:
            feat = F.pixel_unshuffle(feat, downscale_factor=4)

        feat = self.conv_first(feat)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(
            self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest"))
        )
        feat = self.lrelu(
            self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest"))
        )
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


class RealESRGANRestorer(BaseRestorer):
    """Lazy-loading Real-ESRGAN wrapper with tiled inference and configurable scaling."""

    model_label = "Real-ESRGAN"
    default_checkpoint_filename = "RealESRGAN_x4plus.pth"
    netscale = 4

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        device: str = "auto",
        tile_size: int = 256,
        tile_pad: int = 10,
    ) -> None:
        super().__init__(checkpoint_path=checkpoint_path, device=device)
        self.tile_size = int(tile_size)
        self.tile_pad = int(tile_pad)

    def _build_network(self) -> nn.Module:
        return RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            scale=self.netscale,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
        )

    def _tile_process(
        self,
        img_tensor: torch.Tensor,
        tile_size: int,
        tile_pad: int,
    ) -> torch.Tensor:
        """Process tensor tile-by-tile with overlap padding to bound memory usage."""
        assert self._model is not None
        batch, channel, height, width = img_tensor.shape
        output_shape = (batch, channel, height * self.netscale, width * self.netscale)
        output = img_tensor.new_zeros(output_shape)

        tiles_x = math.ceil(width / tile_size)
        tiles_y = math.ceil(height / tile_size)

        for y in range(tiles_y):
            for x in range(tiles_x):
                ofs_x = x * tile_size
                ofs_y = y * tile_size

                input_start_x = ofs_x
                input_end_x = min(ofs_x + tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + tile_size, height)

                input_start_x_pad = max(input_start_x - tile_pad, 0)
                input_end_x_pad = min(input_end_x + tile_pad, width)
                input_start_y_pad = max(input_start_y - tile_pad, 0)
                input_end_y_pad = min(input_end_y + tile_pad, height)

                input_tile = img_tensor[
                    :,
                    :,
                    input_start_y_pad:input_end_y_pad,
                    input_start_x_pad:input_end_x_pad,
                ]

                with torch.inference_mode():
                    output_tile = self._model(input_tile)

                output_start_x = input_start_x * self.netscale
                output_end_x = input_end_x * self.netscale
                output_start_y = input_start_y * self.netscale
                output_end_y = input_end_y * self.netscale

                output_start_x_tile = (input_start_x - input_start_x_pad) * self.netscale
                output_end_x_tile = output_start_x_tile + (
                    input_end_x - input_start_x
                ) * self.netscale
                output_start_y_tile = (input_start_y - input_start_y_pad) * self.netscale
                output_end_y_tile = output_start_y_tile + (
                    input_end_y - input_start_y
                ) * self.netscale

                output[
                    :, :, output_start_y:output_end_y, output_start_x:output_end_x
                ] = output_tile[
                    :,
                    :,
                    output_start_y_tile:output_end_y_tile,
                    output_start_x_tile:output_end_x_tile,
                ]

        return output

    def _run_inference(self, image_rgb: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Enhance and optionally rescale image using RRDBNet (native 4x + Lanczos resize)."""
        assert self._model is not None
        outscale = float(kwargs.get("outscale", 4.0))
        if outscale <= 0 or outscale > 8.0:
            raise ValueError(f"Output scale must be between 0 and 8.0, got {outscale}.")

        tile_size = int(kwargs.get("tile_size", self.tile_size))
        tile_pad = int(kwargs.get("tile_pad", self.tile_pad))

        in_h, in_w = image_rgb.shape[:2]
        inp = image_to_tensor(image_rgb, self.device)

        if tile_size > 0:
            output_tensor = self._tile_process(inp, tile_size=tile_size, tile_pad=tile_pad)
        else:
            with torch.inference_mode():
                output_tensor = self._model(inp)

        out_rgb = tensor_to_image(output_tensor)

        if not math.isclose(outscale, float(self.netscale), rel_tol=1e-4):
            target_w = max(1, int(round(in_w * outscale)))
            target_h = max(1, int(round(in_h * outscale)))
            out_rgb = cv2.resize(
                out_rgb, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4
            )
            out_rgb = np.ascontiguousarray(out_rgb)

        return out_rgb
