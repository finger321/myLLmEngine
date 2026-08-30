"""Qwen3 model components used by mini-vLLM."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from ..cache import ContiguousKVCache
from ..distributed import ParallelContext
from ..layers.attention import Qwen3Attention, Qwen3TPAttention
from ..layers.mlp import SwiGLUFFN, TensorParallelSwiGLUFFN
from ..layers.norm import RMSNorm


class Qwen3DecoderLayer(nn.Module):
    """One Qwen3 decoder layer for the M1 dense model.

    The layer uses the standard explicit residual form:

    ``x = x + self_attn(input_layernorm(x))``

    ``x = x + mlp(post_attention_layernorm(x))``

    The layer accepts an optional cache for incremental decoding.

    Args:
        hidden_size: Model hidden dimension.
        intermediate_size: FFN intermediate dimension.
        num_attention_heads: Number of query attention heads.
        num_key_value_heads: Number of key/value heads used by GQA.
        head_dim: Dimension of each attention head. If omitted, it is computed
            by ``Qwen3Attention``.
        max_position_embeddings: Maximum position supported by RoPE.
        rope_theta: RoPE frequency base from the Qwen3 configuration.
        rms_norm_eps: Epsilon used by all RMSNorm layers in this layer.
        bias: Whether linear projections use bias. Qwen3 Dense uses False.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int | None = None,
        max_position_embeddings: int = 4096,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        bias: bool = False,
    ) -> None:
        super().__init__()

        self.input_layernorm = RMSNorm(
            hidden_size,
            eps=rms_norm_eps,
        )
        self.self_attn = Qwen3Attention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
            bias=bias,
        )
        self.post_attention_layernorm = RMSNorm(
            hidden_size,
            eps=rms_norm_eps,
        )
        self.mlp = SwiGLUFFN(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            bias=bias,
        )

    def forward(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        kv_cache: ContiguousKVCache | None = None,
    ) -> Tensor:
        """Apply one decoder layer with an optional KV cache.

        Args:
            hidden_states: Input tensor with shape
                ``[batch_size, seq_len, hidden_size]``.
            positions: Position ids with shape ``[batch_size, seq_len]`` or
                shared position ids with shape ``[seq_len]``.
            kv_cache: Cache belonging to this decoder layer.

        Returns:
            Tensor with shape ``[batch_size, seq_len, hidden_size]``.

        """
        x = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            positions,
            kv_cache=kv_cache,
        )
        x = x + self.mlp(
            self.post_attention_layernorm(x)
        )
        return x


class Qwen3TPDecoderLayer(nn.Module):
    """Tensor-parallel Qwen3 decoder layer interface.

    RMSNorm and residual connections operate on the complete hidden states.
    Tensor parallelism is handled inside ``Qwen3TPAttention`` and
    ``TensorParallelSwiGLUFFN``.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        parallel_context: ParallelContext,
        head_dim: int | None = None,
        max_position_embeddings: int = 4096,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        bias: bool = False,
    ) -> None:
        """Create a tensor-parallel Qwen3 decoder layer.

        Args:
            hidden_size: Full model hidden dimension.
            intermediate_size: Full MLP intermediate dimension.
            num_attention_heads: Full-model query head count.
            num_key_value_heads: Full-model key/value head count.
            parallel_context: Current tensor-parallel process context.
            head_dim: Dimension of each attention head.
            max_position_embeddings: Maximum position supported by RoPE.
            rope_theta: RoPE frequency base.
            rms_norm_eps: Epsilon used by all RMSNorm layers.
            bias: Whether attention and MLP projections use bias.
        """
        super().__init__()
        self.input_layernorm = RMSNorm(
            hidden_size,
            eps=rms_norm_eps,
        )
        self.self_attn = Qwen3TPAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            parallel_context=parallel_context,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
            bias=bias,
        )


        self.post_attention_layernorm = RMSNorm(
            hidden_size,
            eps=rms_norm_eps,
        )
        self.mlp = TensorParallelSwiGLUFFN(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            parallel_context=parallel_context,
            bias=bias,
        )

    def forward(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        kv_cache: ContiguousKVCache | None = None,
    ) -> Tensor:
        """Apply one tensor-parallel Qwen3 decoder layer.

        Args:
            hidden_states: Complete hidden states with shape
                ``[batch_size, seq_len, hidden_size]``.
            positions: Position ids with shape ``[batch_size, seq_len]`` or
                ``[seq_len]``.
            kv_cache: KV Cache for this layer on the current rank. It stores
                only the local key/value heads.

        Returns:
            Complete hidden states with shape
            ``[batch_size, seq_len, hidden_size]``.
        """
        x = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            positions,
            kv_cache=kv_cache,
        )
        x = x + self.mlp(
            self.post_attention_layernorm(x)
        )
        return x


class Qwen3Model(nn.Module):
    """Qwen3 transformer body without the language-model head.

    The model consists of token embeddings, a stack of decoder layers, and a
    final RMSNorm. It returns hidden states rather than vocabulary logits.

    Args:
        vocab_size: Size of the token vocabulary.
        hidden_size: Model hidden dimension.
        intermediate_size: FFN intermediate dimension.
        num_hidden_layers: Number of decoder layers.
        num_attention_heads: Number of query attention heads.
        num_key_value_heads: Number of key/value heads used by GQA.
        head_dim: Dimension of each attention head. If omitted, it is computed
            by each ``Qwen3Attention`` instance.
        max_position_embeddings: Maximum position supported by RoPE.
        rope_theta: RoPE frequency base from the Qwen3 configuration.
        rms_norm_eps: Epsilon used by RMSNorm layers.
        bias: Whether linear projections use bias. Qwen3 Dense uses False.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int | None = None,
        max_position_embeddings: int = 4096,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        bias: bool = False,
    ) -> None:
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers

        self.embed_tokens = nn.Embedding(
            vocab_size,
            hidden_size,
        )
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    num_attention_heads=num_attention_heads,
                    num_key_value_heads=num_key_value_heads,
                    head_dim=head_dim,
                    max_position_embeddings=max_position_embeddings,
                    rope_theta=rope_theta,
                    rms_norm_eps=rms_norm_eps,
                    bias=bias,
                )
                for _ in range(num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(
            hidden_size,
            eps=rms_norm_eps,
        )

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        kv_caches: Sequence[ContiguousKVCache] | None = None,
    ) -> Tensor:
        """Run the transformer body and return hidden states.

        Args:
            input_ids: Integer token ids with shape ``[batch_size, seq_len]``.
            positions: Position ids with shape ``[batch_size, seq_len]`` or
                shared position ids with shape ``[seq_len]``.
            kv_caches: One cache per decoder layer. If omitted, the model
                performs ordinary full-sequence attention.

        Returns:
            Hidden states with shape ``[batch_size, seq_len, hidden_size]``.

        """
        if kv_caches is not None and len(kv_caches) != self.num_hidden_layers:
            raise ValueError(
                "kv_caches must contain exactly one cache per decoder layer"
            )

        hidden_states = self.embed_tokens(input_ids)

        for layer_idx, layer in enumerate(self.layers):
            layer_cache = (
                None if kv_caches is None else kv_caches[layer_idx]
            )
            hidden_states = layer(
                hidden_states,
                positions,
                kv_cache=layer_cache,
            )
        hidden_states = self.norm(hidden_states)

        return hidden_states


class Qwen3TPModel(nn.Module):
    """Tensor-parallel Qwen3 transformer body interface.

    The first TP model version keeps token embeddings, the final RMSNorm, and
    the output hidden-state layout replicated on every rank. Tensor
    parallelism is applied inside each ``Qwen3TPDecoderLayer``.

    Every rank receives the complete hidden states and returns complete hidden
    states with shape ``[batch_size, seq_len, hidden_size]``. The projection
    layers and the attention/MLP internals perform the required collectives.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        parallel_context: ParallelContext,
        head_dim: int | None = None,
        max_position_embeddings: int = 4096,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        bias: bool = False,
    ) -> None:
        """Create a tensor-parallel Qwen3 transformer body.

        Args:
            vocab_size: Size of the token vocabulary.
            hidden_size: Full model hidden dimension.
            intermediate_size: Full MLP intermediate dimension.
            num_hidden_layers: Number of decoder layers.
            num_attention_heads: Full-model query head count.
            num_key_value_heads: Full-model key/value head count.
            parallel_context: Current tensor-parallel process context.
            head_dim: Dimension of each attention head.
            max_position_embeddings: Maximum position supported by RoPE.
            rope_theta: RoPE frequency base.
            rms_norm_eps: Epsilon used by RMSNorm layers.
            bias: Whether linear projections use bias.
        """
        super().__init__()
        if vocab_size <= 0:
                raise ValueError("vocab_size must be positive")
        if num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.parallel_context = parallel_context
        self.embed_tokens = nn.Embedding(
            vocab_size,
            hidden_size,
        )
        self.layers = nn.ModuleList(
            [
                Qwen3TPDecoderLayer(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    num_attention_heads=num_attention_heads,
                    num_key_value_heads=num_key_value_heads,
                    parallel_context=parallel_context,
                    head_dim=head_dim,
                    max_position_embeddings=max_position_embeddings,
                    rope_theta=rope_theta,
                    rms_norm_eps=rms_norm_eps,
                    bias=bias,
                )
                for _ in range(num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(
            hidden_size,
            eps=rms_norm_eps,
        )

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        kv_caches: Sequence[ContiguousKVCache] | None = None,
    ) -> Tensor:
        """Run the tensor-parallel transformer body.

        Args:
            input_ids: Token ids with shape ``[batch_size, seq_len]``.
            positions: Position ids with shape ``[batch_size, seq_len]`` or
                shared position ids with shape ``[seq_len]``.
            kv_caches: One per-layer cache on the current rank. Each cache
                stores only the local key/value heads.

        Returns:
            Complete hidden states with shape
            ``[batch_size, seq_len, hidden_size]``.
        """
        if kv_caches is not None and len(kv_caches) != self.num_hidden_layers:
            raise ValueError(
                "kv_caches must contain exactly one cache per decoder layer"
            )

        hidden_states = self.embed_tokens(input_ids)

        for layer_idx, layer in enumerate(self.layers):
            layer_cache = (
                None if kv_caches is None else kv_caches[layer_idx]
            )
            hidden_states = layer(
                hidden_states,
                positions,
                kv_cache=layer_cache,
            )
        hidden_states = self.norm(hidden_states)

        return hidden_states


class Qwen3TPForCausalLM(nn.Module):
    """Tensor-parallel Qwen3 model with a replicated LM head.

    In the first TP implementation, every rank keeps a complete copy of
    ``lm_head``. Since ``Qwen3TPModel`` returns complete hidden states, no
    additional collective communication is needed for the vocabulary
    projection. The logits produced by every rank should therefore be the
    same.

    Vocabulary-parallel output projection can be introduced later as an
    optimization without changing the transformer-body interface.

    Args:
        vocab_size: Size of the token vocabulary.
        hidden_size: Full model hidden dimension.
        intermediate_size: Full MLP intermediate dimension.
        num_hidden_layers: Number of decoder layers.
        num_attention_heads: Full-model query head count.
        num_key_value_heads: Full-model key/value head count.
        parallel_context: Current tensor-parallel process context.
        head_dim: Dimension of each attention head.
        max_position_embeddings: Maximum position supported by RoPE.
        rope_theta: RoPE frequency base.
        rms_norm_eps: Epsilon used by RMSNorm layers.
        bias: Whether linear projections use bias.
        tie_word_embeddings: Whether ``lm_head`` shares weights with the
            input token embedding.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        parallel_context: ParallelContext,
        head_dim: int | None = None,
        max_position_embeddings: int = 4096,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        bias: bool = False,
        tie_word_embeddings: bool = False,
    ) -> None:
        super().__init__()

        self.model = Qwen3TPModel(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            parallel_context=parallel_context,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
            bias=bias,
        )

        # The first version uses a replicated vocabulary projection. Each
        # rank owns the complete hidden-to-vocabulary matrix.
        self.lm_head = nn.Linear(
            hidden_size,
            vocab_size,
            bias=False,
        )

        if tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        kv_caches: Sequence[ContiguousKVCache] | None = None,
    ) -> Tensor:
        """Run the TP model and return complete vocabulary logits.

        Args:
            input_ids: Integer token ids with shape
                ``[batch_size, seq_len]``.
            positions: Position ids with shape ``[batch_size, seq_len]`` or
                shared position ids with shape ``[seq_len]``.
            kv_caches: One cache per decoder layer on the current rank.

        Returns:
            Logits with shape ``[batch_size, seq_len, vocab_size]``.
        """
        hidden_states = self.model(
            input_ids,
            positions,
            kv_caches=kv_caches,
        )
        return self.lm_head(hidden_states)


class Qwen3ForCausalLM(nn.Module):
    """Qwen3 transformer body plus the language-model projection head.

    The module returns vocabulary logits for every input position. Generation
    and sampling logic will be implemented later in the engine layer.

    Args:
        vocab_size: Size of the token vocabulary.
        hidden_size: Model hidden dimension.
        intermediate_size: FFN intermediate dimension.
        num_hidden_layers: Number of decoder layers.
        num_attention_heads: Number of query attention heads.
        num_key_value_heads: Number of key/value heads used by GQA.
        head_dim: Dimension of each attention head.
        max_position_embeddings: Maximum position supported by RoPE.
        rope_theta: RoPE frequency base from the Qwen3 configuration.
        rms_norm_eps: Epsilon used by RMSNorm layers.
        bias: Whether linear projections use bias. Qwen3 Dense uses False.
        tie_word_embeddings: Whether ``lm_head`` shares weights with the
            input token embedding.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_hidden_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int | None = None,
        max_position_embeddings: int = 4096,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        bias: bool = False,
        tie_word_embeddings: bool = False,
    ) -> None:
        super().__init__()

        self.model = Qwen3Model(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
            bias=bias,
        )
        self.lm_head = nn.Linear(
            hidden_size,
            vocab_size,
            bias=False,
        )

        if tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        kv_caches: Sequence[ContiguousKVCache] | None = None,
    ) -> Tensor:
        """Run the model and return vocabulary logits.

        Args:
            input_ids: Integer token ids with shape ``[batch_size, seq_len]``.
            positions: Position ids with shape ``[batch_size, seq_len]`` or
                shared position ids with shape ``[seq_len]``.
            kv_caches: One cache per decoder layer, passed to the transformer
                body for incremental decoding.

        Returns:
            Logits with shape ``[batch_size, seq_len, vocab_size]``.

        """

        hidden_state = self.model(
            input_ids,
            positions,
            kv_caches=kv_caches,
        )

        logits = self.lm_head(hidden_state)
        return logits
