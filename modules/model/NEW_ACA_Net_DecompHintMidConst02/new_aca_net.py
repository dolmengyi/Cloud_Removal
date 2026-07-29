"""Baseline-input CA-Flash ACA model with fixed mid-level HSI hint injection."""

from __future__ import annotations

import torch
from torch import nn

from ..baseline.ACA_CRNet import ACA_CRNet, ResBlock, ResBlock_att
from ..baseline.ca_flash import ConAttn as FlashConAttn
from .blocks import FeatureProjection, RMSNorm2d
from .decomposition import FeatureDecomposition
from .encoders import HSIEncoder, SAREncoder


class NEW_ACA_Net(nn.Module):
    """Use input hint plus fixed-scale mid-feature HSI complement injection."""

    def __init__(
        self,
        *,
        sar_channels: int = 2,
        hsi_channels: int = 13,
        feat_channels: int = 32,
        encoder_depth: int = 2,
        aca_layers: int = 16,
        alpha: float = 0.1,
        hsi_hint_channels: int = 8,
        mid_hint_blocks: tuple[int, ...] = (8, 12),
        mid_hint_scale: float = 0.02,
        return_decomposition: bool = True,
    ) -> None:
        super().__init__()
        self.return_decomposition = bool(return_decomposition)
        self.hsi_hint_channels = int(hsi_hint_channels)
        self.mid_hint_blocks = frozenset(int(block) for block in mid_hint_blocks)

        self.sar_encoder = SAREncoder(
            sar_channels,
            feat_channels,
            depth=encoder_depth,
        )
        self.hsi_encoder = HSIEncoder(
            hsi_channels,
            feat_channels,
            depth=encoder_depth,
        )
        self.decomposition = FeatureDecomposition(feat_channels)
        self.hsi_hint_proj = FeatureProjection(feat_channels, self.hsi_hint_channels)
        self.mid_hint_norm = RMSNorm2d(feat_channels)
        self.register_buffer(
            "mid_hint_scale",
            torch.tensor(float(mid_hint_scale)),
            persistent=True,
        )
        self.aca = ACA_CRNet(
            in_channels=sar_channels + hsi_channels + self.hsi_hint_channels,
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

        hsi_comp_feat = decomposed["hsi_complement_feat"]
        hsi_hint = self.hsi_hint_proj(hsi_comp_feat)
        mid_hint = self.mid_hint_norm(hsi_comp_feat)

        aca_input = torch.cat([sar, cloudy_hsi, hsi_hint], dim=1)
        residual = aca_input
        block_idx = 0
        for layer in self.aca.net:
            residual = layer(residual)
            if isinstance(layer, (ResBlock, ResBlock_att)):
                block_idx += 1
                if block_idx in self.mid_hint_blocks:
                    residual = residual + self.mid_hint_scale * mid_hint
        prediction = cloudy_hsi + residual

        if not self.return_decomposition:
            return prediction

        return {
            "prediction": prediction,
            "pred": prediction,
            "residual": residual,
            "hsi_hint": hsi_hint,
            "mid_hint": mid_hint,
            "aca_input": aca_input,
            "sar_feat": sar_feat,
            "hsi_feat": hsi_feat,
            "common_feat": decomposed["common_feat"],
            "sar_complement_feat": decomposed["sar_complement_feat"],
            "hsi_complement_feat": decomposed["hsi_complement_feat"],
            "occlusion_feat": decomposed["occlusion_feat"],
        }


__all__ = ["NEW_ACA_Net"]
