"""Baseline-style concat(sar,hsi) trunk with cross-attention fed by a shared memory.

Unlike the earlier HsiOnlyCrossAc family (Q=hsi only, K and V built from different
manually-picked feature subsets), this family restores the baseline's trunk input
(Q built from concat(sar, cloudy_hsi), matching ACA_BaselineNet) and treats K/V the
way standard cross-attention does: a single ``memory`` tensor, with K and V being
two independently-learned projections of that *same* memory — not two different
hand-picked tensors.

Memory for this variant: ``concat(common_feat, sar_complement_feat, hsi_complement_feat)``
— all three FeatureDecomposition outputs (the full "FDT 3-feat" set), including the
riskier hsi_complement_feat. Since K and V are now independent learned projections of
the SAME memory (not a hand-picked split), the projections themselves can learn to
suppress the risky channels where they hurt, rather than us hard-excluding them.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..ACA_Net_CrossAttSmile import CrossConAttn
from ..ACA_Net_FeatureHintSmile.blocks import FeatureProjection
from ..ACA_Net_FeatureHintSmile.decomposition import FeatureDecomposition
from ..ACA_Net_FeatureHintSmile.encoders import HSIEncoder, SAREncoder
from ..baseline.ACA_CRNet import ResBlock, init_weights


class CrossAttBlock(nn.Module):
    """Baseline ResBlock_att shape, but Q=current trunk, K/V=shared external memory."""

    def __init__(self, channels: int, alpha: float = 0.1) -> None:
        super().__init__()
        self.target_net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
        )
        self.key_down = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.ReLU(True),
        )
        self.value_down = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.ReLU(True),
        )
        self.attention = CrossConAttn(channels)
        self.alpha = float(alpha)

    def forward(
        self,
        x: torch.Tensor,
        key_source: torch.Tensor,
        value_source: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_half = self.target_net(x)
        key_half = self.key_down(key_source)
        value_half = self.value_down(value_source)
        if target_half.shape != key_half.shape or target_half.shape != value_half.shape:
            raise RuntimeError(
                "cross AC half-resolution shape mismatch: "
                f"{tuple(target_half.shape)}, {tuple(key_half.shape)}, "
                f"{tuple(value_half.shape)}"
            )

        attended_half = self.attention(target_half, key_half, value_half)
        attended = F.interpolate(
            attended_half,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        delta = attended - x
        return self.alpha * attended + x, delta, attended_half


class ConcatCrossAcMemoryDecomp3Net(nn.Module):
    """Q = concat(sar, cloudy_hsi) trunk (baseline input). K,V = projections of
    the same memory = concat(sar_feat, common_feat).

    Network flow::

        sar ── SAREncoder ──► sar_feat ─┐
        cloudy_hsi ── HSIEncoder ──► hsi_feat ─┴─► FeatureDecomposition ─► common_feat, sar_complement_feat, hsi_complement_feat
                                                                                    │
                                        memory = concat(common_feat, sar_complement_feat, hsi_complement_feat)
        memory ─► key_projection ─► K
        memory ─► value_projection ─► V

        concat(sar, cloudy_hsi) ─► stem ─► state (baseline's 16-block trunk layout)
          state ─► ResBlock x8 ─► [Q=state, K, V ─► CrossConAttn] (index 8)  ─► ResBlock x3
                 ─► [Q=state, K, V ─► CrossConAttn] (index 12) ─► ResBlock x3
          state ─► output(3x3 conv) ─► residual
          prediction = cloudy_hsi + residual
    """

    CROSS_INDICES = (8, 12)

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
        if aca_layers != 16:
            raise ValueError(
                "ConcatCrossAcMemoryDecomp3Net expects the baseline 16-block ACA layout"
            )
        self.return_details = bool(return_details)
        self.sar_encoder = SAREncoder(sar_channels, feat_channels, depth=encoder_depth)
        self.hsi_encoder = HSIEncoder(hsi_channels, feat_channels, depth=encoder_depth)
        self.decomposition = FeatureDecomposition(feat_channels)
        # Shared memory = concat(common, sar_complement, hsi_complement); K and V are two independent
        # projections of this SAME tensor (standard cross-attention convention).
        memory_channels = feat_channels * 3
        self.key_projection = FeatureProjection(memory_channels, feat_channels)
        self.value_projection = FeatureProjection(memory_channels, feat_channels)

        # Baseline-style trunk input: concat(sar, cloudy_hsi).
        self.stem = nn.Sequential(
            nn.Conv2d(sar_channels + hsi_channels, feat_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
        )
        blocks: list[nn.Module] = []
        for index in range(aca_layers):
            if index in self.CROSS_INDICES:
                blocks.append(CrossAttBlock(feat_channels, alpha=alpha))
            else:
                blocks.append(ResBlock(feat_channels, feat_channels, alpha))
        self.blocks = nn.ModuleList(blocks)
        self.output = nn.Conv2d(feat_channels, hsi_channels, kernel_size=3, stride=1, padding=1)

        init_weights(self, "kaiming-uniform")

    def _build_memory(
        self,
        *,
        sar_feat: torch.Tensor,
        common: torch.Tensor,
        sar_complement: torch.Tensor,
        hsi_complement: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([common, sar_complement, hsi_complement], dim=1)

    def forward(self, sar: torch.Tensor, cloudy_hsi: torch.Tensor):
        sar_feat = self.sar_encoder(sar)
        hsi_feat = self.hsi_encoder(cloudy_hsi)
        decomposed = self.decomposition(sar_feat, hsi_feat)
        common = decomposed["common_feat"]
        sar_complement = decomposed["sar_complement_feat"]
        hsi_complement = decomposed["hsi_complement_feat"]
        occlusion = decomposed["occlusion_feat"]

        memory = self._build_memory(
            sar_feat=sar_feat,
            common=common,
            sar_complement=sar_complement,
            hsi_complement=hsi_complement,
        )
        key = self.key_projection(memory)
        value = self.value_projection(memory)

        aca_input = torch.cat([sar, cloudy_hsi], dim=1)
        state = self.stem(aca_input)
        cross_delta1 = cross_delta2 = None
        cross_attended1_half = cross_attended2_half = None
        trunk_after_cross1 = trunk_after_cross2 = None
        for index, block in enumerate(self.blocks):
            if isinstance(block, CrossAttBlock):
                state, delta, attended_half = block(state, key, value)
                if index == self.CROSS_INDICES[0]:
                    cross_delta1 = delta
                    cross_attended1_half = attended_half
                    trunk_after_cross1 = state
                else:
                    cross_delta2 = delta
                    cross_attended2_half = attended_half
                    trunk_after_cross2 = state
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
            "sar_feat": sar_feat,
            "hsi_feat": hsi_feat,
            "common_feat": common,
            "sar_complement_feat": sar_complement,
            "hsi_complement_feat": hsi_complement,
            "occlusion_feat": occlusion,
            "memory": memory,
            "key": key,
            "value": value,
            "aca_input": aca_input,
            "trunk_feat": state,
            "trunk_after_cross1": trunk_after_cross1,
            "trunk_after_cross2": trunk_after_cross2,
            "cross_delta1": cross_delta1,
            "cross_delta2": cross_delta2,
            "cross_attended1_half": cross_attended1_half,
            "cross_attended2_half": cross_attended2_half,
            "hsi_hint": hsi_complement,
            "sar_memory": key,
        }


def build_model(**kwargs) -> ConcatCrossAcMemoryDecomp3Net:
    return ConcatCrossAcMemoryDecomp3Net(**kwargs)


__all__ = ["ConcatCrossAcMemoryDecomp3Net", "CrossAttBlock", "build_model"]
