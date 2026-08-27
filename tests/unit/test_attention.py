"""Unit tests for attention layers."""

import torch

from mini_vllm.cache import ContiguousKVCache
from mini_vllm.layers.attention import Qwen3Attention


def make_attention() -> Qwen3Attention:
    return Qwen3Attention(
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=16,
    )


def test_attention_preserves_hidden_state_shape_with_gqa():
    attention = make_attention()
    hidden_states = torch.randn(2, 5, 16)
    positions = torch.arange(5).expand(2, -1)

    output = attention(hidden_states, positions)

    assert output.shape == hidden_states.shape
    assert torch.isfinite(output).all()


def test_attention_accepts_shared_positions():
    attention = make_attention()
    hidden_states = torch.randn(2, 5, 16)
    positions = torch.arange(5)

    output = attention(hidden_states, positions)

    assert output.shape == hidden_states.shape


def test_attention_is_causal():
    torch.manual_seed(0)
    attention = make_attention().eval()
    prefix = torch.randn(1, 3, 16)
    future = torch.randn(1, 2, 16)
    full_input = torch.cat((prefix, future), dim=1)

    prefix_output = attention(prefix, torch.arange(3))
    full_output = attention(full_input, torch.arange(5))

    assert torch.allclose(
        prefix_output,
        full_output[:, :3],
        atol=1e-5,
        rtol=1e-5,
    )


def test_attention_supports_gradient_propagation():
    attention = make_attention()
    hidden_states = torch.randn(2, 4, 16, requires_grad=True)
    positions = torch.arange(4)

    attention(hidden_states, positions).sum().backward()

    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()


def test_attention_cache_matches_full_sequence_attention():
    torch.manual_seed(0)
    attention = make_attention().eval()
    prefix = torch.randn(1, 4, 16)
    next_hidden = torch.randn(1, 1, 16)
    full_hidden = torch.cat((prefix, next_hidden), dim=1)

    full_output = attention(full_hidden, torch.arange(5))

    cache = ContiguousKVCache(
        batch_size=1,
        num_kv_heads=attention.num_key_value_heads,
        max_seq_len=8,
        head_dim=attention.head_dim,
        device=prefix.device,
        dtype=prefix.dtype,
    )
    prefix_output = attention(
        prefix,
        torch.arange(4),
        kv_cache=cache,
    )
    decode_output = attention(
        next_hidden,
        torch.tensor([[4]]),
        kv_cache=cache,
    )

    assert cache.seq_len == 5
    assert torch.allclose(
        prefix_output,
        full_output[:, :4],
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.allclose(
        decode_output,
        full_output[:, 4:],
        atol=1e-5,
        rtol=1e-5,
    )
