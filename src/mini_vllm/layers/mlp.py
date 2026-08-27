"""Feed-forward layers used by mini-vLLM models."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn


class SwiGLUFFN(nn.Module):
    """Qwen3's dense SwiGLU feed-forward network.

    The computation is:

    ``down_proj(silu(gate_proj(x)) * up_proj(x))``

    The module supports arbitrary leading dimensions, so both of the
    following input layouts are valid:

    - ``[batch_size, seq_len, hidden_size]``
    - ``[num_tokens, hidden_size]``

    Args:
        hidden_size: Input and output feature dimension.
        intermediate_size: Inner FFN feature dimension.
        bias: Whether the three linear projections use bias. Qwen3 Dense
            uses ``False``.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = False,
    ) -> None:
        super().__init__()

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias,
        )
        self.up_proj = nn.Linear(
            hidden_size,
            intermediate_size,
            bias=bias,
        )
        self.down_proj = nn.Linear(
            intermediate_size,
            hidden_size,
            bias=bias,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply the SwiGLU FFN.

        Args:
            x: Input tensor with shape ``[..., hidden_size]``.

        Returns:
            Output tensor with shape ``[..., hidden_size]``.
        """
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)
