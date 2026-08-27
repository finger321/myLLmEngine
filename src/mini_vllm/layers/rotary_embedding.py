"""Rotary positional embedding implementations."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply Qwen3's half-split rotary embedding to ``x``.

    Args:
        x: Tensor with shape ``[..., head_dim]``.
        cos: Cosine values broadcastable to the first half of ``x``.
        sin: Sine values broadcastable to the first half of ``x``.

    Returns:
        A tensor with the same shape and dtype as ``x``.
    """
    input_dtype = x.dtype
    x_float = x.float()
    x_first, x_second = x_float.chunk(2, dim=-1)

    rotated_first = x_first * cos - x_second * sin
    rotated_second = x_second * cos + x_first * sin

    return torch.cat((rotated_first, rotated_second), dim=-1).to(input_dtype)


class RotaryEmbedding(nn.Module):
    """Apply Rotary Positional Embedding to Qwen3 query and key tensors.

    The tensor layout follows Qwen3's attention implementation:

    - ``q``: ``[batch_size, num_query_heads, seq_len, head_dim]``
    - ``k``: ``[batch_size, num_kv_heads, seq_len, head_dim]``
    - ``positions``: ``[batch_size, seq_len]``

    For the simple case where every batch item uses the same positions,
    ``positions`` may also have shape ``[seq_len]``.

    Args:
        head_dim: Size of one attention head. Qwen3 applies RoPE to the full
            head dimension.
        max_position_embeddings: Maximum position covered by the precomputed
            cosine and sine cache.
        base: RoPE frequency base, called ``rope_theta`` in Qwen3 config.
    """

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 4096,
        base: float = 10000.0,
    ) -> None:
        super().__init__()

        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("head_dim must be a positive even integer")
        if max_position_embeddings <= 0:
            raise ValueError("max_position_embeddings must be positive")
        if base <= 0:
            raise ValueError("base must be positive")

        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        inv_freq = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                / self.head_dim
            )
        )
        position_values = torch.arange(
            self.max_position_embeddings, dtype=torch.float32
        )
        freqs = torch.outer(position_values, inv_freq)

        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(
        self,
        positions: Tensor,
        q: Tensor,
        k: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Rotate Qwen3 query and key tensors according to position ids.

        Args:
            positions: Integer position ids with shape ``[batch_size, seq_len]``
                or shared position ids with shape ``[seq_len]``.
            q: Query tensor with shape
                ``[batch_size, num_query_heads, seq_len, head_dim]``.
            k: Key tensor with shape
                ``[batch_size, num_kv_heads, seq_len, head_dim]``.

        Returns:
            A tuple ``(q_rotated, k_rotated)`` with the same shapes and dtypes
            as ``q`` and ``k`` respectively.

        Raises:
            ValueError: If tensor shapes or position ids do not match the
                interface contract.
        """
        if q.ndim != 4 or k.ndim != 4:
            raise ValueError(
                "q and k must have shape [batch, heads, seq_len, head_dim]"
            )
        if q.shape[0] != k.shape[0]:
            raise ValueError("q and k must have the same batch size")
        if q.shape[2] != k.shape[2]:
            raise ValueError("q and k must have the same seq_len")
        if q.shape[-1] != self.head_dim or k.shape[-1] != self.head_dim:
            raise ValueError("q and k last dimension must equal head_dim")

        batch_size = q.shape[0]
        seq_len = q.shape[2]

        if positions.ndim == 1:
            if positions.numel() != seq_len:
                raise ValueError("positions and q/k must have the same seq_len")
            positions = positions.unsqueeze(0).expand(batch_size, -1)
        elif positions.ndim == 2:
            if positions.shape != (batch_size, seq_len):
                raise ValueError(
                    "positions must have shape [batch_size, seq_len]"
                )
        else:
            raise ValueError(
                "positions must have shape [seq_len] or [batch_size, seq_len]"
            )

        positions = positions.to(device=self.cos.device, dtype=torch.long)
        if positions.numel() > 0:
            if (
                positions.min() < 0
                or positions.max() >= self.max_position_embeddings
            ):
                raise ValueError("positions are outside the RoPE cache range")

        # [B, L, D/2] -> [B, 1, L, D/2], broadcasting over attention heads.
        cos = self.cos[positions].unsqueeze(1)
        sin = self.sin[positions].unsqueeze(1)

        q_rotated = apply_rotary_emb(q, cos, sin)
        k_rotated = apply_rotary_emb(k, cos, sin)

        return q_rotated, k_rotated
