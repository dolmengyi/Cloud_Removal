"""Two-stage 2-channel SAR + 13-band Sentinel-2 fixed-memory restoration."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..ACA_Net_CrossAttSmile.cross_attention import CrossConAttn
from ..ACA_Net_FeatureHintSmile.blocks import FeatureProjection
from ..ACA_Net_FeatureHintSmile.decomposition import FeatureDecomposition
from ..ACA_Net_FeatureHintSmile.encoders import HSIEncoder, SAREncoder
from ..baseline.ACA_CRNet import init_weights


class JointValueStem(nn.Module):
    """Encode aligned SAR and cloudy Sentinel-2 values without normalization."""

    def __init__(self, sar_channels: int, hsi_channels: int, feat_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(sar_channels + hsi_channels, feat_channels, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(feat_channels, feat_channels, 3, padding=1),
        )

    def forward(self, sar: torch.Tensor, hsi: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([sar, hsi], dim=1))


class FixedMemoryCrossRestorationBlock(nn.Module):
    """Stage-specific projections over fixed Common-K and joint SAR-HSI-V sources."""

    def __init__(self, hsi_channels: int, feat_channels: int) -> None:
        super().__init__()
        self.query_down = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, 3, stride=2, padding=1), nn.ReLU(True)
        )
        self.key_down = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, 3, stride=2, padding=1), nn.ReLU(True)
        )
        self.value_down = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, 3, stride=2, padding=1), nn.ReLU(True)
        )
        self.cross_attention = CrossConAttn(feat_channels)
        self.raw_hsi_projection = nn.Sequential(
            nn.Conv2d(hsi_channels, feat_channels, 3, padding=1), nn.ReLU(True)
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(feat_channels * 2, feat_channels, 1), nn.ReLU(True)
        )
        self.residual_head = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, 3, padding=1, padding_mode="reflect"),
            nn.ReLU(True),
            nn.Conv2d(feat_channels, hsi_channels, 3, padding=1),
        )

    def zero_init_output(self) -> None:
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    def forward(self, image, query_source, key_source, value_source):
        query = self.query_down(query_source)
        key = self.key_down(key_source)
        value = self.value_down(value_source)
        if query.shape != key.shape or query.shape != value.shape:
            raise RuntimeError(
                f"cross Q/K/V mismatch: {tuple(query.shape)}, {tuple(key.shape)}, "
                f"{tuple(value.shape)}"
            )
        hint_half = self.cross_attention(query, key, value)
        hint = F.interpolate(
            hint_half, size=image.shape[-2:], mode="bilinear", align_corners=True
        )
        raw_hsi_feat = self.raw_hsi_projection(image)
        fused = self.fusion(torch.cat([hint, raw_hsi_feat], dim=1))
        residual = self.residual_head(fused)
        return image + residual, residual, hint, raw_hsi_feat


class FdtCrossFixedJointValue13BandNet(nn.Module):
    """Fixed-memory model dedicated to 2 SAR + 13 Sentinel-2 channels."""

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
        if sar_channels != 2 or hsi_channels != 13:
            raise ValueError("this model is dedicated to 2-channel SAR and 13-band Sentinel-2")
        self.return_details = bool(return_details)
        self.sar_encoder = SAREncoder(sar_channels, feat_channels, depth=encoder_depth)
        self.hsi_encoder = HSIEncoder(hsi_channels, feat_channels, depth=encoder_depth)
        self.decomposition = FeatureDecomposition(feat_channels)
        self.query_projection = FeatureProjection(feat_channels * 2, feat_channels)
        self.key_projection = FeatureProjection(feat_channels, feat_channels)
        self.query_refresh = FeatureProjection(feat_channels * 2, feat_channels)
        self.fixed_joint_value = JointValueStem(sar_channels, hsi_channels, feat_channels)
        self.stage1_restorer = FixedMemoryCrossRestorationBlock(hsi_channels, feat_channels)
        self.stage2_restorer = FixedMemoryCrossRestorationBlock(hsi_channels, feat_channels)

        init_weights(self, "kaiming-uniform")
        self.stage1_restorer.zero_init_output()
        self.stage2_restorer.zero_init_output()

    def forward(self, sar: torch.Tensor, cloudy_hsi: torch.Tensor):
        if sar.size(1) != 2 or cloudy_hsi.size(1) != 13:
            raise ValueError(
                f"expected SAR/HSI channels 2/13, got {sar.size(1)}/{cloudy_hsi.size(1)}"
            )
        sar_feat = self.sar_encoder(sar)
        hsi_feat = self.hsi_encoder(cloudy_hsi)
        features = self.decomposition(sar_feat, hsi_feat)
        common = features["common_feat"]
        hsi_complement = features["hsi_complement_feat"]

        query1 = self.query_projection(torch.cat([common, hsi_complement], dim=1))
        common_key = self.key_projection(common)
        joint_value = self.fixed_joint_value(sar, cloudy_hsi)
        stage1, residual1, hint1, raw_hsi_feat1 = self.stage1_restorer(
            cloudy_hsi, query1, common_key, joint_value
        )
        refreshed_hsi = self.hsi_encoder(stage1)
        query2 = self.query_refresh(torch.cat([query1, refreshed_hsi], dim=1))
        prediction, residual2, hint2, raw_hsi_feat2 = self.stage2_restorer(
            stage1, query2, common_key, joint_value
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
            "hint1": hint1,
            "hint2": hint2,
            "query1": query1,
            "query2": query2,
            "common_key": common_key,
            "joint_value1": joint_value,
            "joint_value2": joint_value,
            "raw_hsi_feat1": raw_hsi_feat1,
            "raw_hsi_feat2": raw_hsi_feat2,
            "aca_input": query1,
            "hsi_hint": hsi_complement,
            "sar_memory": common_key,
            **features,
        }


def build_model(**kwargs) -> FdtCrossFixedJointValue13BandNet:
    return FdtCrossFixedJointValue13BandNet(**kwargs)


__all__ = [
    "FdtCrossFixedJointValue13BandNet",
    "FixedMemoryCrossRestorationBlock",
    "JointValueStem",
    "build_model",
]
