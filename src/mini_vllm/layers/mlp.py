"""Feed-forward layers used by mini-vLLM models."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn
from ..layers.parallel_linear import ColumnParallelLinear, RowParallelLinear
from ..distributed import ParallelContext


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


class TensorParallelSwiGLUFFN(nn.Module):
    """Tensor-parallel SwiGLU feed-forward network interface.

    The expected projection layout is:

    ``Column(gate) -> SiLU/multiply -> Row(down)``

    The gate and up projections return local intermediate features. The down
    projection consumes those local features and uses an AllReduce to produce
    the complete hidden dimension.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        parallel_context: ParallelContext,
        bias: bool = False,
    ) -> None:
        """Create a tensor-parallel SwiGLU FFN.

        Args:
            hidden_size: Full input and output hidden dimension.
            intermediate_size: Full SwiGLU intermediate dimension.
            parallel_context: Current tensor-parallel process context.
            bias: Whether the parallel projections use bias.
        """
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive")
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.parallel_context = parallel_context
        self.use_bias = bias

        assert intermediate_size % parallel_context.world_size == 0
        self.gate_proj = ColumnParallelLinear(
            in_features=hidden_size,
            out_features=intermediate_size,
            world_size=parallel_context.world_size,
            rank=parallel_context.rank,
            bias=bias,
            gather_output=False,
        )
        self.up_proj = ColumnParallelLinear(
            in_features=hidden_size,
            out_features=intermediate_size,
            world_size=parallel_context.world_size,
            rank=parallel_context.rank,
            bias=bias,
            gather_output=False,
        )
        self.down_proj = RowParallelLinear(
            in_features=intermediate_size,
            out_features=hidden_size,
            world_size=parallel_context.world_size,
            rank=parallel_context.rank,
            bias=bias,
            input_is_parallel=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply the tensor-parallel SwiGLU FFN.

        Args:
            x: Input tensor with shape ``[..., hidden_size]``.

        Returns:
            Output tensor with shape ``[..., hidden_size]``.
        """
        local_gate = F.silu(self.gate_proj(x))
        local_up = self.up_proj(x)

        out = self.down_proj(local_gate * local_up)

        return out