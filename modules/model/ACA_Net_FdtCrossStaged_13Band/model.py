"""13-band clone of staged SAR-structure then HSI-spectrum cross attention."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..ACA_Net_CrossAttSmile.cross_attention import CrossConAttn
from ..ACA_Net_FeatureHintSmile.blocks import FeatureProjection
from ..ACA_Net_FeatureHintSmile.decomposition import FeatureDecomposition
from ..ACA_Net_FeatureHintSmile.encoders import HSIEncoder, SAREncoder
from ..baseline.ACA_CRNet import init_weights


class StagedCrossFeatureBlock(nn.Module):
    def __init__(self, feat_channels: int) -> None:
        super().__init__()
        self.query_down = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, 3, stride=2, padding=1),
            nn.ReLU(True),
        )
        self.key_down = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, 3, stride=2, padding=1),
            nn.ReLU(True),
        )
        self.value_down = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, 3, stride=2, padding=1),
            nn.ReLU(True),
        )
        self.cross_attention = CrossConAttn(feat_channels)

    def forward(
        self,
        query_source: torch.Tensor,
        key_source: torch.Tensor,
        value_source: torch.Tensor,
    ) -> torch.Tensor:
        query = self.query_down(query_source)
        key = self.key_down(key_source)
        value = self.value_down(value_source)
        if query.shape != key.shape or query.shape != value.shape:
            raise RuntimeError(
                "cross Q/K/V shape mismatch: "
                f"{tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}"
            )
        feature_half = self.cross_attention(query, key, value)
        return F.interpolate(
            feature_half,
            size=query_source.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )


class FdtCrossStagedNet13(nn.Module):
    """Two unshared feature-space cross stages and one 13-band residual."""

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
        self.sar_value_projection = FeatureProjection(feat_channels * 2, feat_channels)
        self.hsi_value_projection = FeatureProjection(feat_channels * 2, feat_channels)
        self.sar_structure_cross = StagedCrossFeatureBlock(feat_channels)
        self.hsi_spectrum_cross = StagedCrossFeatureBlock(feat_channels)
        self.reconstruction_head = nn.Sequential(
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

        init_weights(self, "kaiming-uniform")
        nn.init.zeros_(self.reconstruction_head[-1].weight)
        nn.init.zeros_(self.reconstruction_head[-1].bias)

    def forward(self, sar: torch.Tensor, cloudy_hsi: torch.Tensor):
        if sar.shape[1] != 2 or cloudy_hsi.shape[1] != 13:
            raise ValueError(
                "expected SAR [B,2,H,W] and HSI [B,13,H,W], got "
                f"{tuple(sar.shape)} and {tuple(cloudy_hsi.shape)}"
            )
        sar_input_feat = self.sar_encoder(sar)
        hsi_input_feat = self.hsi_encoder(cloudy_hsi)
        decomposed = self.decomposition(sar_input_feat, hsi_input_feat)
        common = decomposed["common_feat"]
        hsi_complement = decomposed["hsi_complement_feat"]
        sar_complement = decomposed["sar_complement_feat"]

        sar_value = self.sar_value_projection(torch.cat([common, sar_complement], dim=1))
        feature_after_sar = self.sar_structure_cross(
            hsi_input_feat, common, sar_value
        )
        hsi_value = self.hsi_value_projection(torch.cat([common, hsi_complement], dim=1))
        feature_after_hsi = self.hsi_spectrum_cross(
            feature_after_sar, common, hsi_value
        )

        residual = self.reconstruction_head(feature_after_hsi)
        prediction = cloudy_hsi + residual
        if not self.return_details:
            return prediction
        return {
            "prediction": prediction,
            "pred": prediction,
            "residual": residual,
            "hsi_input_feat": hsi_input_feat,
            "common_feat": common,
            "sar_complement_feat": sar_complement,
            "feature_after_sar": feature_after_sar,
            "hsi_complement_feat": hsi_complement,
            "feature_after_hsi": feature_after_hsi,
        }


def build_model(**kwargs) -> FdtCrossStagedNet13:
    return FdtCrossStagedNet13(**kwargs)


__all__ = ["FdtCrossStagedNet13", "StagedCrossFeatureBlock", "build_model"]
