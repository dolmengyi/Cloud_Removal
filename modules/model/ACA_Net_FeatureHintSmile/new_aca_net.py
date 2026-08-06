"""Feature-space HSI-complement ACA model for SMILE-CR."""

from __future__ import annotations

import torch
from torch import nn

from ..baseline.ACA_CRNet import ACA_CRNet
from ..baseline.ca_flash import ConAttn as FlashConAttn
from .blocks import FeatureProjection
from .decomposition import FeatureDecomposition
from .encoders import HSIEncoder, SAREncoder


class ACA_FeatureHintNet(nn.Module):
    def __init__(
        self,
        *,
        sar_channels: int = 2,
        hsi_channels: int = 6,
        feat_channels: int = 32,
        encoder_depth: int = 2,
        aca_layers: int = 16,
        alpha: float = 0.1,
        return_details: bool = True,
    ) -> None:
        super().__init__()
        self.return_details = bool(return_details)
        self.sar_encoder = SAREncoder(sar_channels, feat_channels, depth=encoder_depth)
        self.hsi_encoder = HSIEncoder(hsi_channels, feat_channels, depth=encoder_depth)
        self.decomposition = FeatureDecomposition(feat_channels)
        self.aca_input_proj = FeatureProjection(feat_channels * 3, feat_channels)
        self.aca = ACA_CRNet(
            in_channels=feat_channels,
            out_channels=hsi_channels,
            alpha=alpha,
            num_layers=aca_layers,
            feature_sizes=feat_channels,
            ca=FlashConAttn,
            is_baseline=True,
        )

    def forward(
        self,
        sar: torch.Tensor,
        cloudy_hsi: torch.Tensor,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        sar_feat = self.sar_encoder(sar)
        hsi_feat = self.hsi_encoder(cloudy_hsi)
        decomposed = self.decomposition(sar_feat, hsi_feat)
        hsi_complement_feat = decomposed["hsi_complement_feat"]
        aca_input = self.aca_input_proj(
            torch.cat([sar_feat, hsi_feat, hsi_complement_feat], dim=1)
        )

        residual = aca_input
        for layer in self.aca.net:
            residual = layer(residual)
        prediction = cloudy_hsi + residual

        if not self.return_details:
            return prediction
        return {
            "prediction": prediction,
            "pred": prediction,
            "residual": residual,
            "hsi_hint": hsi_complement_feat,
            "aca_input": aca_input,
            "sar_feat": sar_feat,
            "hsi_feat": hsi_feat,
            "common_feat": decomposed["common_feat"],
            "sar_complement_feat": decomposed["sar_complement_feat"],
            "hsi_complement_feat": hsi_complement_feat,
            "occlusion_feat": decomposed["occlusion_feat"],
        }


__all__ = ["ACA_FeatureHintNet"]

