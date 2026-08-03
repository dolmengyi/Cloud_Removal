"""Flash-SDPA cross variant of the local ACA contextual attention."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _sdpa(query, key, value, *, dropout_p=0.0, scale=None):
    kwargs = {"dropout_p": dropout_p}
    if scale is not None:
        kwargs["scale"] = scale
    return F.scaled_dot_product_attention(
        query.contiguous(), key.contiguous(), value.contiguous(), **kwargs
    )


class CrossConAttn(nn.Module):
    """Query the SAR memory from the current optical restoration feature."""

    def __init__(
        self,
        channels: int = 32,
        *,
        num_heads: int = 4,
        softmax_scale: float = 1.0,
        flash_dtype=None,
        lambda_init: float = 1e-3,
        lambda_max: float = 0.1,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        hidden_channels = channels // 4
        if hidden_channels <= 0:
            raise ValueError("channels must be at least 4")

        self.channels = channels
        self.num_heads = num_heads
        self.softmax_scale = softmax_scale
        self.flash_dtype = flash_dtype
        self.lambda_max = float(lambda_max)
        ratio = torch.tensor(float(lambda_init) / float(lambda_max), dtype=torch.float32)
        self.lambda_logit = nn.Parameter(torch.logit(ratio))

        # Standard cross-attention: independent learned projections, with Q from
        # the optical target and K/V from one shared SAR memory.
        self.query = nn.Conv2d(channels, channels, kernel_size=1)
        self.key = nn.Conv2d(channels, channels, kernel_size=1)
        self.value = nn.Conv2d(channels, channels, kernel_size=1)

        # Preserve the query-conditioned ACA contrast filter used by the Flash baseline.
        self.linear_weight = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )
        self.bias = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )
        self.linear = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.LeakyReLU(0.2, True),
        )

    def _attention_context(self, tensor: torch.Tensor):
        if tensor.is_cuda and tensor.dtype in (torch.float16, torch.bfloat16):
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)
        return nullcontext()

    def _attention_dtype(self, tensor: torch.Tensor) -> torch.dtype:
        if tensor.is_cuda and self.flash_dtype is not None:
            return self.flash_dtype
        return tensor.dtype

    def _gate_scale(self) -> torch.Tensor:
        return self.lambda_max * torch.sigmoid(self.lambda_logit)

    def forward(
        self,
        target: torch.Tensor,
        key_source: torch.Tensor,
        value_source: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if value_source is None:
            value_source = key_source
        if target.shape != key_source.shape or target.shape != value_source.shape:
            raise ValueError(
                "target, key, and value source shapes must match, got "
                f"{tuple(target.shape)}, {tuple(key_source.shape)}, and "
                f"{tuple(value_source.shape)}"
            )

        q_features = self.query(target.contiguous())
        k_features = self.key(key_source.contiguous())
        v_features = self.value(value_source.contiguous())
        batch, channels, height, width = q_features.shape
        tokens = height * width
        head_dim = channels // self.num_heads

        def split_heads(features: torch.Tensor) -> torch.Tensor:
            sequence = features.flatten(2).transpose(1, 2).contiguous()
            return sequence.view(batch, tokens, self.num_heads, head_dim).transpose(1, 2)

        q = split_heads(q_features)
        # Keep the baseline's normalized-key similarity convention.
        k = split_heads(F.normalize(k_features.float(), dim=1, eps=1e-4).to(k_features.dtype))
        v = split_heads(v_features)

        weight = self.linear_weight(q_features).flatten(2).transpose(1, 2)[:, None, :, :]
        bias = self.bias(q_features).flatten(2).transpose(1, 2)[:, None, :, :]
        attention_dtype = self._attention_dtype(q)
        q_attn = q.to(attention_dtype)
        k_attn = k.to(attention_dtype)
        v_attn = v.to(attention_dtype)
        weighted_v = (weight.to(attention_dtype) * v_attn).contiguous()
        bias_attn = bias.to(attention_dtype).expand(-1, self.num_heads, -1, head_dim).contiguous()

        with self._attention_context(q_attn):
            attended = _sdpa(q_attn, k_attn, v_attn, scale=self.softmax_scale)
            weighted = _sdpa(q_attn, k_attn, weighted_v, scale=self.softmax_scale)
            bias_value = _sdpa(q_attn, k_attn, bias_attn, scale=self.softmax_scale)[..., :1]

        attended = attended.to(v.dtype)
        weighted = weighted.to(v.dtype)
        bias_value = bias_value.to(v.dtype)
        background = weighted.mean(dim=2, keepdim=True)
        gate = F.relu(weighted - background + bias_value)
        output = attended + self._gate_scale().to(attended.dtype) * gate
        output = output.transpose(1, 2).reshape(batch, tokens, channels)
        output = output.transpose(1, 2).reshape(batch, channels, height, width).contiguous()
        return self.linear(output) + target


__all__ = ["CrossConAttn"]
