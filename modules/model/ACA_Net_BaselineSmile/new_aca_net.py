"""SAR + cloudy Landsat-8 ACA baseline for SMILE-CR."""

from __future__ import annotations

import torch
from torch import nn

from ..baseline.ACA_CRNet import ACA_CRNet
from ..baseline.ca_flash import ConAttn as FlashConAttn


class ACA_BaselineNet(nn.Module):
    """Original ACA input: concatenate SAR and cloudy optical data only."""

    def __init__(
        self,
        *,
        sar_channels: int = 2,
        hsi_channels: int = 6,
        feat_channels: int = 32,
        aca_layers: int = 16,
        alpha: float = 0.1,
        return_details: bool = True,
    ) -> None:
        super().__init__()
        self.return_details = bool(return_details)
        self.aca = ACA_CRNet(
            in_channels=sar_channels + hsi_channels,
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
        aca_input = torch.cat([sar, cloudy_hsi], dim=1)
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
            "aca_input": aca_input,
        }


__all__ = ["ACA_BaselineNet"]

