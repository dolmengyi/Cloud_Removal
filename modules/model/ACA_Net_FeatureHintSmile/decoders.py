"""Candidate and mask decoders for NEW_ACA_Net."""

from __future__ import annotations

import torch
from torch import nn

from .aca import ResBlock, ResBlock_att
from .blocks import ConvBlock, FeatureProjection


class ACAFeatureDecoder(nn.Module):
    """ACA-CRNet style body for a single feature tensor."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        feature_channels: int,
        alpha: float = 0.1,
        num_layers: int = 16,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        layers: list[nn.Module] = [
            # Same front lift used by ACA-CRNet, but input is aca_input_feat/mask_feat.
            nn.Conv2d(in_channels, feature_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
        ]
        for idx in range(num_layers):
            # Same attention placement policy as ACA-CRNet: middle and 3/4 depth.
            if idx == num_layers // 2 or idx == num_layers * 3 // 4:
                layers.append(ResBlock_att(feature_channels, feature_channels, alpha))
            else:
                layers.append(ResBlock(feature_channels, feature_channels, alpha))
        layers.append(nn.Conv2d(feature_channels, out_channels, kernel_size=3, stride=1, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RestorationDecoder(nn.Module):
    """Build aca_input_feat and predict a cloud-free HSI candidate."""

    def __init__(
        self,
        feat_channels: int,
        hsi_channels: int,
        *,
        alpha: float = 0.1,
        num_layers: int = 16,
    ) -> None:
        super().__init__()
        self.aca_input_proj = FeatureProjection(feat_channels * 3, feat_channels)
        self.aca_decoder = ACAFeatureDecoder(
            feat_channels,
            hsi_channels,
            feature_channels=feat_channels,
            alpha=alpha,
            num_layers=num_layers,
        )

    def forward(
        self,
        common_feat: torch.Tensor,
        sar_complement_feat: torch.Tensor,
        hsi_complement_feat: torch.Tensor,
        cloudy_hsi: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # aca_input_feat: restoration feature consumed by the ACA-style decoder, (B, C, H, W).
        aca_input_feat = self.aca_input_proj(
            torch.cat([common_feat, sar_complement_feat, hsi_complement_feat], dim=1)
        )
        residual = self.aca_decoder(aca_input_feat)
        candidate = cloudy_hsi + residual
        return {
            "aca_input_feat": aca_input_feat,
            "candidate": candidate,
        }


class MaskDecoder(nn.Module):
    """Build mask_feat and predict a band-wise pixel mask."""

    def __init__(
        self,
        feat_channels: int,
        hsi_channels: int,
    ) -> None:
        super().__init__()
        self.mask_feat_proj = FeatureProjection(feat_channels, feat_channels)
        self.mask_head = nn.Sequential(
            # Keep mask prediction local and conservative when no mask label is available.
            ConvBlock(feat_channels, feat_channels, kernel_size=3),
            nn.Conv2d(feat_channels, hsi_channels, kernel_size=1),
        )

    def forward(
        self,
        occlusion_feat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # mask_feat: occlusion-aware feature consumed by the mask decoder, (B, C, H, W).
        mask_feat = self.mask_feat_proj(occlusion_feat)
        mask = torch.sigmoid(self.mask_head(mask_feat))
        return {
            "mask_feat": mask_feat,
            "mask": mask,
        }


class SelectiveReconstructor(nn.Module):
    """Blend candidate and cloudy_hsi with a predicted mask."""

    def forward(
        self,
        cloudy_hsi: torch.Tensor,
        candidate: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # mask=1 selects candidate; mask=0 preserves cloudy_hsi.
        return mask * candidate + (1.0 - mask) * cloudy_hsi


__all__ = [
    "ACAFeatureDecoder",
    "MaskDecoder",
    "RestorationDecoder",
    "SelectiveReconstructor",
]



