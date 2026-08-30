"""Attention layers used by mini-vLLM models."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from ..cache import ContiguousKVCache
from ..distributed import ParallelContext
from .norm import RMSNorm
from .parallel_linear import ColumnParallelLinear, RowParallelLinear
from .rotary_embedding import RotaryEmbedding


class Qwen3Attention(nn.Module):
    """Qwen3 grouped-query self-attention for the M1 dense model.

    The layer supports both full-sequence attention and incremental decoding
    with a contiguous KV cache.

    Tensor layouts:

    - ``hidden_states``: ``[batch_size, seq_len, hidden_size]``
    - projected Q: ``[batch_size, num_attention_heads, seq_len, head_dim]``
    - projected K/V: ``[batch_size, num_key_value_heads, seq_len, head_dim]``
    - output: ``[batch_size, seq_len, hidden_size]``

    Args:
        hidden_size: Model hidden dimension.
        num_attention_heads: Number of query attention heads.
        num_key_value_heads: Number of key/value heads used by GQA.
        head_dim: Dimension of each attention head. If omitted, it is
            computed as ``hidden_size // num_attention_heads``.
        max_position_embeddings: Maximum sequence position supported by RoPE.
        rope_theta: RoPE frequency base from the Qwen3 configuration.
        rms_norm_eps: Epsilon used by the Q/K RMSNorm layers.
        bias: Whether Q/K/V/O projections use bias. Qwen3 Dense uses False.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int | None = None,
        max_position_embeddings: int = 4096,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        bias: bool = False,
    ) -> None:
        super().__init__()

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if num_attention_heads <= 0:
            raise ValueError("num_attention_heads must be positive")
        if num_key_value_heads <= 0:
            raise ValueError("num_key_value_heads must be positive")
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )

        if head_dim is None:
            if hidden_size % num_attention_heads != 0:
                raise ValueError(
                    "hidden_size must be divisible by num_attention_heads"
                )
            head_dim = hidden_size // num_attention_heads
        elif head_dim <= 0:
            raise ValueError("head_dim must be positive")

        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = num_attention_heads // num_key_value_heads
        self.head_dim = head_dim

        self.q_proj = nn.Linear(
            hidden_size,
            num_attention_heads * head_dim,
            bias=bias,
        )
        self.k_proj = nn.Linear(
            hidden_size,
            num_key_value_heads * head_dim,
            bias=bias,
        )
        self.v_proj = nn.Linear(
            hidden_size,
            num_key_value_heads * head_dim,
            bias=bias,
        )
        self.o_proj = nn.Linear(
            num_attention_heads * head_dim,
            hidden_size,
            bias=bias,
        )

        # Qwen3 applies these norms on the final head dimension D.
        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)

        self.rotary_emb = RotaryEmbedding(
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            base=rope_theta,
        )

    def forward(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        kv_cache: ContiguousKVCache | None = None,
    ) -> Tensor:
        """Apply Qwen3 self-attention with an optional KV cache.

        Args:
            hidden_states: Input tensor with shape
                ``[batch_size, seq_len, hidden_size]``.
            positions: Position ids with shape ``[batch_size, seq_len]`` or
                shared position ids with shape ``[seq_len]``.
            kv_cache: Cache for this transformer layer. New keys and values
                are appended when the cache is provided.

        Returns:
            Tensor with shape ``[batch_size, seq_len, hidden_size]``.

        """
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape [batch_size, seq_len, hidden_size]"
            )
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError("hidden_states last dimension must equal hidden_size")

        b, seq_len, _ = hidden_states.shape

        # 获取qkv
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        # 分成head 和 head_dim
        q = q.view(b, seq_len, self.num_attention_heads, self.head_dim)
        k = k.view(b, seq_len, self.num_key_value_heads, self.head_dim)
        v = v.view(b, seq_len, self.num_key_value_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = self.rotary_emb(positions, q, k)

        if kv_cache is not None:
            # Keep the cache in its compact GQA layout. Repeat K/V only for
            # the attention computation below.
            kv_cache.append(k, v)
            k, v = kv_cache.get()

        # Prefill has q_len == k_len and needs a causal mask. During
        # single-token decode, q_len == 1 while K/V contains the past and
        # current token, so every cached position is valid.
        is_causal = q.shape[2] == k.shape[2]

        k = k.repeat_interleave(self.num_key_value_groups, dim=1)
        v = v.repeat_interleave(self.num_key_value_groups, dim=1)

        attn_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=is_causal,
            dropout_p=0.0,
        )

        attn_output = (
            attn_output
            .transpose(1, 2)
            .contiguous()
            .view(b, seq_len, self.num_attention_heads * self.head_dim)
        )

        return self.o_proj(attn_output)


class Qwen3TPAttention(nn.Module):
    """Tensor-parallel Qwen3 grouped-query self-attention interface.

    The Q/K/V projections are expected to use Column Parallel Linear and the
    output projection is expected to use Row Parallel Linear. Each rank owns
    only a subset of the query and key/value heads.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        parallel_context: ParallelContext,
        head_dim: int | None = None,
        max_position_embeddings: int = 4096,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        bias: bool = False,
    ) -> None:
        """Create a tensor-parallel Qwen3 attention layer.

        Args:
            hidden_size: Full model hidden dimension.
            num_attention_heads: Full-model query head count.
            num_key_value_heads: Full-model key/value head count.
            parallel_context: Current tensor-parallel process context.
            head_dim: Dimension of each attention head.
            max_position_embeddings: Maximum RoPE position.
            rope_theta: RoPE frequency base.
            rms_norm_eps: Epsilon for Q/K RMSNorm.
            bias: Whether Q/K/V/O projections use bias.
        """
        super().__init__()
        self.parallel_context = parallel_context
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        if head_dim is None:
            if hidden_size % num_attention_heads != 0:
                raise ValueError(
                    "hidden_size must be divisible by num_attention_heads"
                )
            self.head_dim = hidden_size // num_attention_heads
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps


        #基础性的校验
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")

        if num_attention_heads <= 0:
            raise ValueError(
                "num_attention_heads must be positive"
            )

        if num_key_value_heads <= 0:
            raise ValueError(
                "num_key_value_heads must be positive"
            )

        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by "
                "num_key_value_heads"
            )



        assert num_attention_heads % parallel_context.world_size == 0
        self.num_attention_heads_per_rank = num_attention_heads // parallel_context.world_size
        assert num_key_value_heads % parallel_context.world_size == 0
        self.num_key_value_heads_per_rank = num_key_value_heads // parallel_context.world_size
        self.num_key_value_groups = (
            self.num_attention_heads_per_rank
            // self.num_key_value_heads_per_rank
        )

        self.q_proj = ColumnParallelLinear(
            in_features = hidden_size,
            out_features = num_attention_heads * self.head_dim,
            world_size = parallel_context.world_size,
            rank = parallel_context.rank,
            gather_output=False,
            bias=bias,
        )
        self.k_proj = ColumnParallelLinear(
            in_features = hidden_size,
            out_features = num_key_value_heads * self.head_dim,
            world_size = parallel_context.world_size,
            rank = parallel_context.rank,
            gather_output=False,
            bias=bias,
        )
        self.v_proj = ColumnParallelLinear(
            in_features = hidden_size,
            out_features = num_key_value_heads * self.head_dim,
            world_size = parallel_context.world_size,
            rank = parallel_context.rank,
            gather_output=False,
            bias=bias,
        )
        self.o_proj = RowParallelLinear(
            in_features=num_attention_heads * self.head_dim,
            out_features=hidden_size,
            world_size=parallel_context.world_size,
            rank=parallel_context.rank,
            bias=bias,
            input_is_parallel=True,
        )
        self.q_norm = RMSNorm(d_model = self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(d_model = self.head_dim, eps=rms_norm_eps)

        self.rotary_emb = RotaryEmbedding(
            head_dim=self.head_dim,
            max_position_embeddings=max_position_embeddings,
            base=rope_theta,
        )
    def forward(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        kv_cache: ContiguousKVCache | None = None,
    ) -> Tensor:
        """Run tensor-parallel self-attention.

        Args:
            hidden_states: Full hidden states with shape
                ``[batch_size, seq_len, hidden_size]``. Every rank receives
                the complete hidden states.
            positions: Position ids with shape ``[batch_size, seq_len]`` or
                ``[seq_len]``.
            kv_cache: Cache for this layer on the current rank. It stores only
                the local key/value heads.

        Returns:
            Full output hidden states with shape
            ``[batch_size, seq_len, hidden_size]``.
        """
        b, seq_len, d = hidden_states.shape

        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape "
                "[batch_size, seq_len, hidden_size]"
            )
        
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                "hidden_states last dimension must equal hidden_size"
            )


        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(b, seq_len, self.num_attention_heads_per_rank, self.head_dim)

        k = k.view(b, seq_len, self.num_key_value_heads_per_rank, self.head_dim)
        v = v.view(b, seq_len, self.num_key_value_heads_per_rank, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = self.rotary_emb(positions, q, k)

        if kv_cache is not None:
            # Keep the cache in its compact GQA layout. Repeat K/V only for
            # the attention computation below.
            kv_cache.append(k, v)
            k, v = kv_cache.get()

        # Prefill has q_len == k_len and needs a causal mask. During
        # single-token decode, q_len == 1 while K/V contains the past and
        # current token, so every cached position is valid.
        is_causal = q.shape[2] == k.shape[2]

        k = k.repeat_interleave(self.num_key_value_groups, dim=1)
        v = v.repeat_interleave(self.num_key_value_groups, dim=1)

        attn_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=is_causal,
            dropout_p=0.0,
        )

        attn_output = (
            attn_output
            .transpose(1, 2)
            .contiguous()
            .view(b, seq_len, self.num_attention_heads_per_rank * self.head_dim)
        )

        return self.o_proj(attn_output)
