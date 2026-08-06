"""ACA backbone with decomposition-driven SAR/optical cross-attention."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn
from torch.nn import functional as F

from ..ACA_Net_FeatureHintSmile.blocks import FeatureProjection
from ..ACA_Net_FeatureHintSmile.decomposition import FeatureDecomposition
from ..ACA_Net_FeatureHintSmile.encoders import HSIEncoder, SAREncoder
from ..baseline.ACA_CRNet import ResBlock, ResBlock_att, init_weights
from ..baseline.ca_flash import ConAttn as FlashConAttn
from .cross_attention import CrossConAttn


class CrossResBlock(nn.Module):
    """Baseline ACA attention residual block with an external K/V memory."""

    def __init__(self, channels: int, *, alpha: float = 0.1) -> None:
        super().__init__()
        self.target_net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(True),
        )
        self.attention = CrossConAttn(channels)
        self.alpha = float(alpha)

    def forward(self, target: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        half_target = self.target_net(target)
        half_memory = F.interpolate(
            memory,
            size=half_target.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        hint = self.attention(half_target, half_memory)
        hint = F.interpolate(hint, size=target.shape[-2:], mode="bilinear", align_corners=True)
        return target + self.alpha * hint


class ACA_CrossAttNet(nn.Module):
    """Cross-front or cross-both ablation on the 16-block ACA backbone.

    Decomposition routing:
      optical trunk = projection(common, HSI complement)
      SAR memory    = projection(common, SAR complement)
      Q             = current optical trunk state
      K, V          = SAR memory
    """

    ATTENTION_INDICES = (8, 12)

    def __init__(
        self,
        *,
        cross_indices: Iterable[int],
        sar_channels: int = 2,
        hsi_channels: int = 6,
        feat_channels: int = 32,
        encoder_depth: int = 2,
        aca_layers: int = 16,
        alpha: float = 0.1,
        return_details: bool = True,
    ) -> None:
        super().__init__()
        if aca_layers != 16:
            raise ValueError("this controlled ablation expects the baseline's 16 ACA blocks")
        selected = frozenset(int(index) for index in cross_indices)
        if not selected or not selected.issubset(self.ATTENTION_INDICES):
            raise ValueError(f"cross_indices must be a non-empty subset of {self.ATTENTION_INDICES}")

        self.cross_indices = selected
        self.return_details = bool(return_details)
        self.sar_encoder = SAREncoder(sar_channels, feat_channels, depth=encoder_depth)
        self.hsi_encoder = HSIEncoder(hsi_channels, feat_channels, depth=encoder_depth)
        self.decomposition = FeatureDecomposition(feat_channels)
        self.optical_projection = FeatureProjection(feat_channels * 2, feat_channels)
        self.memory_projection = FeatureProjection(feat_channels * 2, feat_channels)

        self.stem = nn.Sequential(
            nn.Conv2d(feat_channels, feat_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(True),
        )
        blocks: list[nn.Module] = []
        for index in range(aca_layers):
            if index in self.ATTENTION_INDICES:
                if index in selected:
                    blocks.append(CrossResBlock(feat_channels, alpha=alpha))
                else:
                    blocks.append(
                        ResBlock_att(
                            feat_channels,
                            feat_channels,
                            alpha,
                            ca=FlashConAttn,
                        )
                    )
            else:
                blocks.append(ResBlock(feat_channels, feat_channels, alpha))
        self.blocks = nn.ModuleList(blocks)
        self.output = nn.Conv2d(feat_channels, hsi_channels, kernel_size=3, padding=1, bias=True)
        init_weights(self, "kaiming-uniform")

    def forward(self, sar: torch.Tensor, cloudy_hsi: torch.Tensor):
        sar_feat = self.sar_encoder(sar)
        hsi_feat = self.hsi_encoder(cloudy_hsi)
        features = self.decomposition(sar_feat, hsi_feat)
        common = features["common_feat"]
        sar_complement = features["sar_complement_feat"]
        hsi_complement = features["hsi_complement_feat"]

        optical = self.optical_projection(torch.cat([common, hsi_complement], dim=1))
        memory = self.memory_projection(torch.cat([common, sar_complement], dim=1))
        state = self.stem(optical)
        for index, block in enumerate(self.blocks):
            if isinstance(block, CrossResBlock):
                state = block(state, memory)
            else:
                state = block(state)
        residual = self.output(state)
        prediction = cloudy_hsi + residual

        if not self.return_details:
            return prediction
        return {
            "prediction": prediction,
            "pred": prediction,
            "residual": residual,
            "aca_input": optical,
            "common_feat": common,
            "sar_complement_feat": sar_complement,
            "hsi_complement_feat": hsi_complement,
            "sar_memory": memory,
        }


def build_cross_front(**kwargs) -> ACA_CrossAttNet:
    return ACA_CrossAttNet(cross_indices=(8,), **kwargs)


def build_cross_both(**kwargs) -> ACA_CrossAttNet:
    return ACA_CrossAttNet(cross_indices=(8, 12), **kwargs)


__all__ = ["ACA_CrossAttNet", "CrossResBlock", "build_cross_both", "build_cross_front"]
