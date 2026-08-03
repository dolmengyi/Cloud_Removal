"""Cross-modal feature decomposition for NEW_ACA_Net."""

from __future__ import annotations

import torch
from torch import nn

from .blocks import FeatureProjection


class CrossModalDecomposition(nn.Module):
    """Split query_feat into common_part and complement_feat using key_feat."""

    def __init__(self, feat_channels: int) -> None:
        super().__init__()
        self.channel_key = nn.Conv2d(feat_channels, 1, kernel_size=1)
        self.channel_query = nn.Conv2d(feat_channels, feat_channels, kernel_size=1)

        self.spatial_key = nn.Conv2d(feat_channels, feat_channels, kernel_size=1)
        self.spatial_query = nn.Conv2d(feat_channels, feat_channels, kernel_size=1)

        self.common_fuse = FeatureProjection(feat_channels * 2, feat_channels)
        self.complement_fuse = FeatureProjection(feat_channels * 2, feat_channels)

    def forward(
        self,
        query_feat: torch.Tensor,
        key_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = query_feat.shape

        # Channel relevance: (B, C, 1, 1), same direction as CMTFusion channel map.
        channel_query = self.channel_query(query_feat).view(b, c, h * w)
        channel_key = self.channel_key(key_feat).view(b, 1, h * w).permute(0, 2, 1)
        channel_relevance = torch.sigmoid(torch.bmm(channel_query, channel_key)).view(b, c, 1, 1)
        channel_irrelevance = 1.0 - channel_relevance

        # Spatial relevance: (B, 1, H, W), same direction as CMTFusion spatial map.
        spatial_query = self.spatial_query(query_feat).view(b, c, h * w).permute(0, 2, 1)
        spatial_key = self.spatial_key(key_feat).view(b, c, h * w).mean(dim=2).unsqueeze(2)
        spatial_relevance = torch.sigmoid(torch.bmm(spatial_query, spatial_key))
        spatial_relevance = spatial_relevance.permute(0, 2, 1).view(b, 1, h, w)
        spatial_irrelevance = 1.0 - spatial_relevance

        # FDT uses relevance for common features and irrelevance for complementary features.
        channel_common = channel_relevance * query_feat
        spatial_common = spatial_relevance * query_feat
        channel_complement = channel_irrelevance * query_feat
        spatial_complement = spatial_irrelevance * query_feat

        # FDT/CMTFusion both merge channel and spatial branches with concat + 1x1 Conv.
        common_part = self.common_fuse(torch.cat([channel_common, spatial_common], dim=1))
        complement_feat = self.complement_fuse(
            torch.cat([channel_complement, spatial_complement], dim=1)
        )
        return common_part, complement_feat


class FeatureDecomposition(nn.Module):
    """Decompose sar_feat and hsi_feat into common/complement/occlusion features."""

    def __init__(self, feat_channels: int) -> None:
        super().__init__()
        self.sar_decompose = CrossModalDecomposition(feat_channels)
        self.hsi_decompose = CrossModalDecomposition(feat_channels)

        self.common_fuse = FeatureProjection(feat_channels * 2, feat_channels)
        self.occlusion_proj = FeatureProjection(feat_channels, feat_channels)

    def forward(
        self,
        sar_feat: torch.Tensor,
        hsi_feat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Internal common candidates keep modality origin; only common_feat is exposed.
        sar_common_part, sar_complement_feat = self.sar_decompose(sar_feat, hsi_feat)
        hsi_common_part, hsi_complement_feat = self.hsi_decompose(hsi_feat, sar_feat)

        # common_feat: final shared representation, shape (B, C, H, W).
        common_feat = self.common_fuse(torch.cat([sar_common_part, hsi_common_part], dim=1))

        # occlusion_feat is derived from cloudy HSI complement, where cloud occlusion lives.
        occlusion_feat = self.occlusion_proj(hsi_complement_feat)

        return {
            "common_feat": common_feat,
            "sar_complement_feat": sar_complement_feat,
            "hsi_complement_feat": hsi_complement_feat,
            "occlusion_feat": occlusion_feat,
        }


__all__ = [
    "CrossModalDecomposition",
    "FeatureDecomposition",
]



