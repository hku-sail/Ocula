"""Attention blocks and encodings used by the recurrent gaze predictor."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel


def mlp(dim: int, mult: int) -> nn.Sequential:
    """A two-layer GELU feed-forward block with a `mult`-times wider hidden layer."""
    return nn.Sequential(nn.Linear(dim, mult * dim), nn.GELU(), nn.Linear(mult * dim, dim))


class PredictorAttention(nn.MultiheadAttention):
    """Batch-first attention with the same projection layout for frozen references.

    PyTorch's batch-first MHA transposes a non-contiguous 3-D input into its packed
    projections. ``linear`` then chooses mm or bmm according to a weight view's
    requires_grad flag, even inside no_grad. Their rounding differs and can change
    later closed-loop actions. Contiguous sequence-first inputs keep the standard
    MHA projections on one path without detaching trainable weights. Inheriting
    MHA preserves all parameter names in existing checkpoints.
    """

    def __init__(self, dim: int, heads: int) -> None:
        # The public forward below takes batch-first tensors. The parent receives
        # sequence-first tensors and must not transpose them again.
        super().__init__(dim, heads, batch_first=False)

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, **kwargs: Any
    ) -> tuple[Tensor, Tensor | None]:
        converted: dict[int, Tensor] = {}
        for tensor in (query, key, value):
            # Preserve identities: standard MHA uses key is value to combine their
            # projections, and query is key is value for self-attention.
            if id(tensor) not in converted:
                converted[id(tensor)] = tensor.transpose(0, 1).contiguous()
        attended, weights = super().forward(
            converted[id(query)], converted[id(key)], converted[id(value)], **kwargs
        )
        return attended.transpose(0, 1), weights


class FourierFeatures(nn.Module):
    """Normalized 2-D coordinates to `dim` features (sin/cos at octave frequencies)."""

    frequencies: Tensor  # buffer

    def __init__(self, dim: int, frequencies: int = 8) -> None:
        super().__init__()
        self.register_buffer(
            "frequencies",
            math.pi * 2.0 ** torch.arange(frequencies, dtype=torch.float32),
            persistent=False,
        )
        self.project = nn.Linear(4 * frequencies + 2, dim)

    def forward(self, xy: Tensor) -> Tensor:
        angles = (xy[..., None] * self.frequencies).flatten(-2)
        return self.project(torch.cat([angles.sin(), angles.cos(), xy], dim=-1))


class CrossBlock(nn.Module):
    """Pre-norm cross-attention to a context set, then a feed-forward layer. The `bias`,
    (heads, queries, keys) for one batch element, is added to the attention logits."""

    def __init__(self, dim: int, heads: int, *, ffn_mult: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attention = PredictorAttention(dim, heads)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = mlp(dim, ffn_mult)

    def forward(self, queries: Tensor, context: Tensor, bias: Tensor) -> Tensor:
        q = self.norm(queries)
        # Biased attention runs on the math kernel: the fused kernels round differently with and
        # without gradients, so training and evaluation decisions would differ.
        with sdpa_kernel(SDPBackend.MATH):
            attended = self.attention(q, context, context, attn_mask=bias, need_weights=False)[0]
        queries = queries + attended
        return queries + self.mlp(self.mlp_norm(queries))


class MemoryBlock(nn.Module):
    """Memory slots attend to each other and to the observation.

    Persistent slot addresses enter queries and keys only, as DETR's query
    positions, so distinct slot content has to come from evidence.
    """

    def __init__(self, dim: int, heads: int, *, ffn_mult: int) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attention = PredictorAttention(dim, heads)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attention = PredictorAttention(dim, heads)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = mlp(dim, ffn_mult)

    def forward(self, memory: Tensor, context: Tensor, addresses: Tensor) -> Tensor:
        content = self.self_norm(memory)
        keyed = content + addresses
        memory = memory + self.self_attention(keyed, keyed, content, need_weights=False)[0]
        query = self.cross_norm(memory) + addresses
        memory = memory + self.cross_attention(query, context, context, need_weights=False)[0]
        return memory + self.mlp(self.mlp_norm(memory))
