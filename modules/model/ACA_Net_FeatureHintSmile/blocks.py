from __future__ import annotations

import torch
from torch import nn


class RMSNorm2d(nn.Module):
    """Batch-size independent normalization for (B, C, H, W) image features."""

    def __init__(self, channels: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize each pixel's channel vector without using batch statistics.
        rms = x.square().mean(dim=1, keepdim=True)
        return x * torch.rsqrt(rms + self.eps) * self.weight


class ConvBlock(nn.Module):
    """Map (B, in_channels, H, W) to (B, out_channels, H/stride, W/stride)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        stride: int = 1,
        use_norm: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        # Reflect padding avoids introducing artificial zero borders in restoration features.
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                padding_mode="reflect",
            )
        ]
        if use_norm:
            layers.append(RMSNorm2d(out_channels))
        layers.append(nn.ReLU(True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    """Refine (B, C, H, W) features while preserving the same shape."""

    def __init__(
        self,
        channels: int,
        *,
        residual_scale: float = 1.0,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.norm = RMSNorm2d(channels)
        # Keep the block shape-preserving so feature names remain valid across stages.
        self.net = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                padding_mode="reflect",
            ),
            nn.ReLU(True),
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                padding_mode="reflect",
            ),
        )
        if zero_init:
            # Start as an identity-like residual path for stable early decomposition training.
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.residual_scale * self.net(self.norm(x))


class FeatureProjection(nn.Module):
    """Project (B, in_channels, H, W) into (B, out_channels, H, W)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        # Collapse concatenated features back to the branch's working channel size.
        self.proj = ConvBlock(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


__all__ = [
    "ConvBlock",
    "FeatureProjection",
    "RMSNorm2d",
    "ResidualBlock",
]



