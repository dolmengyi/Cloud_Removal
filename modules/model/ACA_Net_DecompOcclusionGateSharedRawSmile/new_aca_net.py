"""DecompHint variant with the HSI-complement hint channel REMOVED and a
SHARED (1-channel) occlusion-driven gate added at the output -- RAW-PIXEL
trunk input variant.

Sibling of ACA_Net_DecompOcclusionGateSharedSmile. That model feeds the
ACA_CRNet trunk `concat(sar_feat, hsi_feat)` (encoder feature space). This
variant instead feeds the trunk RAW `concat(sar, cloudy_hsi)` -- i.e. it
matches the original baseline/DecompHint's raw-pixel trunk input exactly,
but keeps the occlusion-driven gate at the output (which the plain baseline
never had). sar_feat/hsi_feat are still computed (needed for
FeatureDecomposition -> occlusion_feat) but no longer feed the trunk.

Purpose: isolate whether the earlier "feat-space input" change actually
mattered, or whether the gate alone (on top of the proven raw-pixel trunk
input) explains the improvement over the plain baseline. If this raw-input +
gate variant matches or beats the feat-input + gate variant, the feat-space
input change wasn't the active ingredient -- the gate was.

    aca_input = concat(sar, cloudy_hsi)      # 2+6 = 8 channels, raw pixels
    residual = aca.net(aca_input)
    gate = sigmoid(gate_head(occlusion_feat))
    prediction = cloudy_hsi + gate * residual
"""

from __future__ import annotations

import torch
from torch import nn

from ..baseline.ACA_CRNet import ACA_CRNet
from ..baseline.ca_flash import ConAttn as FlashConAttn
from .decomposition import FeatureDecomposition
from .encoders import HSIEncoder, SAREncoder


class NEW_ACA_Net(nn.Module):
    """Raw sar+cloudy_hsi ACA input, occlusion-driven SHARED gate at output."""

    def __init__(
        self,
        *,
        sar_channels: int = 2,
        hsi_channels: int = 6,
        feat_channels: int = 32,
        encoder_depth: int = 2,
        aca_layers: int = 16,
        alpha: float = 0.1,
        return_decomposition: bool = True,
    ) -> None:
        super().__init__()
        self.return_decomposition = bool(return_decomposition)

        self.sar_encoder = SAREncoder(sar_channels, feat_channels, depth=encoder_depth)
        self.hsi_encoder = HSIEncoder(hsi_channels, feat_channels, depth=encoder_depth)
        self.decomposition = FeatureDecomposition(feat_channels)
        self.aca = ACA_CRNet(
            in_channels=sar_channels + hsi_channels,
            out_channels=hsi_channels,
            alpha=alpha,
            num_layers=aca_layers,
            feature_sizes=feat_channels,
            ca=FlashConAttn,
            is_baseline=True,
        )
        self.gate_head = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(feat_channels // 2, 1, kernel_size=3, padding=1),
        )
        # zero-init: gate starts at sigmoid(0)=0.5 everywhere, unbiased blend.
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.zeros_(self.gate_head[-1].bias)

    def forward(
        self,
        sar: torch.Tensor,
        cloudy_hsi: torch.Tensor,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        sar_feat = self.sar_encoder(sar)
        hsi_feat = self.hsi_encoder(cloudy_hsi)
        decomposed = self.decomposition(sar_feat, hsi_feat)

        aca_input = torch.cat([sar, cloudy_hsi], dim=1)
        residual = aca_input
        for layer in self.aca.net:
            residual = layer(residual)

        gate = torch.sigmoid(self.gate_head(decomposed["occlusion_feat"]))
        prediction = cloudy_hsi + gate * residual

        if not self.return_decomposition:
            return prediction

        return {
            "prediction": prediction,
            "pred": prediction,
            "residual": residual,
            "gate": gate,
            "aca_input": aca_input,
            "sar_feat": sar_feat,
            "hsi_feat": hsi_feat,
            "common_feat": decomposed["common_feat"],
            "sar_complement_feat": decomposed["sar_complement_feat"],
            "hsi_complement_feat": decomposed["hsi_complement_feat"],
            "occlusion_feat": decomposed["occlusion_feat"],
        }


__all__ = ["NEW_ACA_Net"]
