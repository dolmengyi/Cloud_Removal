"""Baseline-style concat(sar,hsi) trunk; BOTH site 1 and site 2 are now
cross-attention against the shared decomposition memory (Q=trunk state,
K=V=memory) -- site 1 no longer self-attends. See TwoFeatSmile (the parent
this was cloned from) for why site 1 was self-attention there; this variant
tests whether giving site 1 access to the same external memory as site 2
helps, given bypass_self_block cost -9.46dB in earlier ablations (the
self-attention there clearly does a lot of work -- unclear whether that work
specifically needs to be self-attention, or would be as good/better with
access to the SAR/HSI memory instead).

Derived from ``ACA_Net_ConcatCrossAcMemoryDecomp3SelfThenCrossSmile``, which uses
the baseline's own ``ResBlock_att`` + ``ConAttn`` at site 1 (index 8). That
``ConAttn`` is a non-flash, per-pixel patch-matching implementation (loops over
the batch, unfolds patches, does conv2d-based matching) and turned out to need
~29GB by itself at this trunk resolution — it OOM'd even alone on a 47GB GPU.

This variant keeps the same "self-attention at site 1, no memory" idea but
implements it with the already-flash-SDPA ``CrossConAttn`` (the same block
site 2 and the ``*Decomp3Smile`` family use), called self-referentially
(target = key_source = value_source = trunk state). This preserves the ACA
contextual-gating math (``CrossConAttn`` already carries that over from
``ConAttn``, see its docstring) while replacing the expensive patch-matching
attention with ``F.scaled_dot_product_attention``, which is dramatically
cheaper in both memory and compute.

Memory for site 2: ``concat(common_feat, hsi_complement_feat)`` -- TWO features,
not three. sar_complement_feat is dropped.

Why: inference-only diagnostics on the trained *SelfThenCrossFlash checkpoint
(no retraining) converged from three independent angles on sar_complement_feat
carrying essentially no usable signal for this dataset/checkpoint:
  - participation ratio (effective spatial rank) 1.45/32, the lowest of all
    FDT outputs, already inherited from raw sar_feat (1.39/32) and even raw
    SAR input pre-encoder (1.12/2) -- not a decomposition bug, the raw SAR
    channel is nearly rank-1 locally.
  - zeroing just this branch in the trained memory costs only -0.42dB, far
    below common_feat (-2.58dB) or hsi_complement_feat (-0.76dB).
  - a closed-form ridge linear probe predicting (target - cloudy) from
    sar_complement_feat on held-out images scores R^2 = -0.22 (worse than
    predicting the mean); raw SAR input itself scores R^2 = -0.33.
This variant tests whether dropping the branch entirely (freeing its channel
budget for key/value projections) matches or beats the 3-feat original at a
matched training epoch, rather than just zeroing it post-hoc in a network
that was trained expecting it to be present.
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


class SelfAttBlockFlash(nn.Module):
    """Baseline ResBlock_att shape (downsample x2, attend, upsample x2, alpha
    residual), but self-attention (Q=K=V=trunk) via flash-SDPA CrossConAttn
    instead of the memory-hungry ConAttn patch-matching.
    """

    def __init__(self, channels: int, alpha: float = 0.1) -> None:
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
        )
        self.attention = CrossConAttn(channels)
        self.alpha = float(alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.down(x)
        attended_half = self.attention(half, half, half)  # Q=K=V=half: true self-attention
        attended = F.interpolate(
            attended_half,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )
        return self.alpha * attended + x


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


class ConcatCrossAcMemoryDecomp3TwoFeatBothCrossEncStemNet(nn.Module):
    """Q = concat(sar, cloudy_hsi) trunk (baseline input). Site 1 (index 8) is
    flash-SDPA self-attention (Q=K=V=trunk state). Site 2 (index 12) is
    cross-attention against the decomp-3 memory.

    Network flow::

        sar ── SAREncoder ──► sar_feat ─┐
        cloudy_hsi ── HSIEncoder ──► hsi_feat ─┴─► FeatureDecomposition ─► common_feat, sar_complement_feat(unused), hsi_complement_feat
                                                                                    │
                                        memory = concat(common_feat, hsi_complement_feat)  # sar_complement dropped
        memory ─► key_projection ─► K
        memory ─► value_projection ─► V

        concat(sar, cloudy_hsi) ─► stem ─► state (baseline's 16-block trunk layout)
          state ─► ResBlock x8 ─► [SelfAttBlockFlash: Q=K=V=state, flash SDPA] (index 8) ─► ResBlock x3
                 ─► [Q=state, K, V=memory ─► CrossConAttn] (index 12) ─► ResBlock x3
          state ─► output(3x3 conv) ─► residual
          prediction = cloudy_hsi + residual
    """

    SELF_INDEX = 8
    CROSS_INDEX = 12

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
                "ConcatCrossAcMemoryDecomp3TwoFeatBothCrossEncStemNet expects the baseline 16-block ACA layout"
            )
        self.return_details = bool(return_details)
        self.sar_encoder = SAREncoder(sar_channels, feat_channels, depth=encoder_depth)
        self.hsi_encoder = HSIEncoder(hsi_channels, feat_channels, depth=encoder_depth)
        self.decomposition = FeatureDecomposition(feat_channels)
        # Shared memory = concat(common, hsi_complement) -- sar_complement dropped,
        # see module docstring. K and V are two independent projections of this
        # SAME tensor (standard cross-attention convention).
        memory_channels = feat_channels * 2
        self.key_projection = FeatureProjection(memory_channels, feat_channels)
        self.value_projection = FeatureProjection(memory_channels, feat_channels)

        # Trunk input: concat(sar, cloudy_hsi, sar_feat, hsi_feat) -- combines
        # the encoder-to-stem idea (Stage4/EncStem) with both-sites-cross-attn
        # (this variant's own Stage5 base).
        self.stem = nn.Sequential(
            nn.Conv2d(sar_channels + hsi_channels + feat_channels * 2, feat_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
        )
        blocks: list[nn.Module] = []
        for index in range(aca_layers):
            if index in (self.SELF_INDEX, self.CROSS_INDEX):
                # Both attention sites now query the shared decomposition
                # memory (Q=trunk, K=V=memory) -- site 1 no longer self-attends.
                # Tests whether the block that mattered most (bypassing it cost
                # -9.46dB, see investigation notes) does even better with
                # access to the same SAR/HSI memory as site 2, instead of only
                # seeing the trunk's own state.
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
        del sar_feat, sar_complement  # kept in the signature for API parity, unused here
        return torch.cat([common, hsi_complement], dim=1)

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

        aca_input = torch.cat([sar, cloudy_hsi, sar_feat, hsi_feat], dim=1)
        state = self.stem(aca_input)
        self_delta1 = None
        trunk_after_self1 = None
        cross_delta2 = None
        cross_attended2_half = None
        trunk_after_cross2 = None
        for index, block in enumerate(self.blocks):
            if index == self.SELF_INDEX:
                state, delta, _attended_half = block(state, key, value)
                self_delta1 = delta
                trunk_after_self1 = state
            elif index == self.CROSS_INDEX:
                state, delta, attended_half = block(state, key, value)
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
            "trunk_after_self1": trunk_after_self1,
            "trunk_after_cross2": trunk_after_cross2,
            "self_delta1": self_delta1,
            "cross_delta2": cross_delta2,
            "cross_attended2_half": cross_attended2_half,
            "hsi_hint": hsi_complement,
            "sar_memory": key,
        }


def build_model(**kwargs) -> ConcatCrossAcMemoryDecomp3TwoFeatBothCrossEncStemNet:
    return ConcatCrossAcMemoryDecomp3TwoFeatBothCrossEncStemNet(**kwargs)


__all__ = [
    "ConcatCrossAcMemoryDecomp3TwoFeatBothCrossEncStemNet",
    "CrossAttBlock",
    "SelfAttBlockFlash",
    "build_model",
]
