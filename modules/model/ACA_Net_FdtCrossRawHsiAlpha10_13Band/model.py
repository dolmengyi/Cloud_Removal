"""13-band clone of the two-stage Raw-HSI alpha=1.0 model."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..ACA_Net_CrossAttSmile.cross_attention import CrossConAttn
from ..ACA_Net_FeatureHintSmile.blocks import FeatureProjection
from ..ACA_Net_FeatureHintSmile.decomposition import FeatureDecomposition
from ..ACA_Net_FeatureHintSmile.encoders import HSIEncoder, SAREncoder
from ..baseline.ACA_CRNet import init_weights


class SharedRawHsiCrossRestorationBlock(nn.Module):
    """Shared alpha=1 restoration block used by both image stages."""

    def __init__(self, feat_channels: int, hsi_channels: int) -> None:
        super().__init__()
        self.query_down = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, 3, stride=2, padding=1),
            nn.ReLU(True),
        )
        self.memory_down = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, 3, stride=2, padding=1),
            nn.ReLU(True),
        )
        self.cross_attention = CrossConAttn(feat_channels)
        self.raw_hsi_projection = nn.Sequential(
            nn.Conv2d(hsi_channels, feat_channels, kernel_size=3, padding=1),
            nn.ReLU(True),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(feat_channels * 2, feat_channels, kernel_size=1),
            nn.ReLU(True),
        )
        self.residual_head = nn.Sequential(
            nn.Conv2d(
                feat_channels,
                feat_channels,
                kernel_size=3,
                padding=1,
                padding_mode="reflect",
            ),
            nn.ReLU(True),
            nn.Conv2d(feat_channels, hsi_channels, kernel_size=3, padding=1),
        )

    def zero_init_output(self) -> None:
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    def forward(
        self,
        image: torch.Tensor,
        query_source: torch.Tensor,
        memory_source: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        query = self.query_down(query_source)
        memory = self.memory_down(memory_source)
        cross_half = self.cross_attention(query, memory)
        cross_feature = F.interpolate(
            cross_half,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        raw_hsi_feat = self.raw_hsi_projection(image)
        fused = self.fusion(torch.cat([cross_feature, raw_hsi_feat], dim=1))
        residual = self.residual_head(fused)
        return image + residual, residual, cross_feature, raw_hsi_feat


class FdtCrossTwiceRawHsiAlpha10Net13(nn.Module):
    """FDT once, then two shared Raw-HSI cross restorations on 13 bands."""

    def __init__(
        self,
        *,
        sar_channels: int = 2,
        hsi_channels: int = 13,
        feat_channels: int = 32,
        encoder_depth: int = 2,
        return_details: bool = True,
    ) -> None:
        super().__init__()
        if hsi_channels != 13:
            raise ValueError(f"this model requires 13 HSI bands, got {hsi_channels}")
        self.return_details = bool(return_details)
        self.sar_encoder = SAREncoder(sar_channels, feat_channels, depth=encoder_depth)
        self.hsi_encoder = HSIEncoder(hsi_channels, feat_channels, depth=encoder_depth)
        self.decomposition = FeatureDecomposition(feat_channels)
        self.query_projection = FeatureProjection(feat_channels * 2, feat_channels)
        self.memory_projection = FeatureProjection(feat_channels * 2, feat_channels)
        self.shared_restorer = SharedRawHsiCrossRestorationBlock(feat_channels, hsi_channels)
        self.query_refresh = FeatureProjection(feat_channels * 2, feat_channels)

        init_weights(self, "kaiming-uniform")
        self.shared_restorer.zero_init_output()

    def forward(self, sar: torch.Tensor, cloudy_hsi: torch.Tensor):
        if sar.shape[1] != 2 or cloudy_hsi.shape[1] != 13:
            raise ValueError(
                "expected SAR [B,2,H,W] and HSI [B,13,H,W], got "
                f"{tuple(sar.shape)} and {tuple(cloudy_hsi.shape)}"
            )
        sar_feat = self.sar_encoder(sar)
        hsi_feat = self.hsi_encoder(cloudy_hsi)
        decomposed = self.decomposition(sar_feat, hsi_feat)
        common = decomposed["common_feat"]
        hsi_complement = decomposed["hsi_complement_feat"]
        sar_complement = decomposed["sar_complement_feat"]
        query1 = self.query_projection(torch.cat([common, hsi_complement], dim=1))
        memory = self.memory_projection(torch.cat([common, sar_complement], dim=1))

        stage1, residual1, cross_feature1, raw_hsi_feat1 = self.shared_restorer(
            cloudy_hsi, query1, memory
        )
        refreshed_hsi = self.hsi_encoder(stage1)
        query2 = self.query_refresh(torch.cat([query1, refreshed_hsi], dim=1))
        prediction, residual2, cross_feature2, raw_hsi_feat2 = self.shared_restorer(
            stage1, query2, memory
        )

        if not self.return_details:
            return prediction
        return {
            "prediction": prediction,
            "pred": prediction,
            "residual": prediction - cloudy_hsi,
            "stage1": stage1,
            "residual1": residual1,
            "residual2": residual2,
            "cross_feature1": cross_feature1,
            "cross_feature2": cross_feature2,
            "raw_hsi_feat1": raw_hsi_feat1,
            "raw_hsi_feat2": raw_hsi_feat2,
            "common_feat": common,
            "hsi_complement_feat": hsi_complement,
            "sar_complement_feat": sar_complement,
        }


def build_model(**kwargs) -> FdtCrossTwiceRawHsiAlpha10Net13:
    return FdtCrossTwiceRawHsiAlpha10Net13(**kwargs)


__all__ = ["FdtCrossTwiceRawHsiAlpha10Net13", "build_model"]
