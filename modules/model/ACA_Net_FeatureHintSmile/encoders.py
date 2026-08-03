"""Input encoders for NEW_ACA_Net."""

from __future__ import annotations

import torch
from torch import nn

from .blocks import ConvBlock


class ModalityEncoder(nn.Module):
    """Encode one modality from (B, in_channels, H, W) to (B, feat_channels, H, W)."""

    def __init__(
        self,
        in_channels: int,
        feat_channels: int,
        *,
        depth: int = 2,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")

        layers: list[nn.Module] = []
        for idx in range(depth):
            # ACA-CRNet first lifts image channels to feature channels with 3x3 Conv + ReLU.
            # stride=1 keeps H,W unchanged so later mask/candidate can align with cloudy input.
            layers.append(
                ConvBlock(
                    in_channels if idx == 0 else feat_channels,
                    feat_channels,
                    kernel_size=3,
                    stride=1,
                )
            )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SAREncoder(nn.Module):
    """Encode SAR input into sar_feat."""

    def __init__(
        self,
        sar_channels: int,
        feat_channels: int,
        *,
        depth: int = 2,
    ) -> None:
        super().__init__()
        self.encoder = ModalityEncoder(sar_channels, feat_channels, depth=depth)

    def forward(self, sar: torch.Tensor) -> torch.Tensor:
        # sar_feat: SAR-specific input representation, shape (B, feat_channels, H, W).
        sar_feat = self.encoder(sar)
        return sar_feat


class HSIEncoder(nn.Module):
    """Encode cloudy HSI/optical input into hsi_feat."""

    def __init__(
        self,
        hsi_channels: int,
        feat_channels: int,
        *,
        depth: int = 2,
    ) -> None:
        super().__init__()
        self.encoder = ModalityEncoder(hsi_channels, feat_channels, depth=depth)

    def forward(self, hsi: torch.Tensor) -> torch.Tensor:
        # hsi_feat: cloudy HSI/optical representation, shape (B, feat_channels, H, W).
        hsi_feat = self.encoder(hsi)
        return hsi_feat


__all__ = [
    "HSIEncoder",
    "ModalityEncoder",
    "SAREncoder",
]



