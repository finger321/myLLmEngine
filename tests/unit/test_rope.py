"""Unit tests for rotary positional embeddings."""

import pytest
import torch

from mini_vllm.layers.rotary_embedding import RotaryEmbedding


def test_rope_preserves_shape_and_dtype_with_gqa_heads():
    q = torch.randn(2, 4, 3, 8, dtype=torch.float32)
    k = torch.randn(2, 2, 3, 8, dtype=torch.float32)
    positions = torch.arange(3).expand(2, -1)
    rope = RotaryEmbedding(head_dim=8, max_position_embeddings=16)

    q_rotated, k_rotated = rope(positions, q, k)

    assert q_rotated.shape == q.shape
    assert k_rotated.shape == k.shape
    assert q_rotated.dtype == q.dtype
    assert k_rotated.dtype == k.dtype


def test_rope_accepts_shared_one_dimensional_positions():
    q = torch.randn(2, 4, 3, 8)
    k = torch.randn(2, 2, 3, 8)
    positions = torch.arange(3)
    rope = RotaryEmbedding(head_dim=8, max_position_embeddings=16)

    q_rotated, k_rotated = rope(positions, q, k)

    assert q_rotated.shape == q.shape
    assert k_rotated.shape == k.shape


def test_position_zero_does_not_change_query_or_key():
    q = torch.randn(1, 2, 3, 8)
    k = torch.randn(1, 1, 3, 8)
    positions = torch.zeros(1, 3, dtype=torch.long)
    rope = RotaryEmbedding(head_dim=8, max_position_embeddings=16)

    q_rotated, k_rotated = rope(positions, q, k)

    assert torch.allclose(q_rotated, q, atol=1e-6, rtol=1e-6)
    assert torch.allclose(k_rotated, k, atol=1e-6, rtol=1e-6)


def test_rope_matches_half_split_reference_formula():
    torch.manual_seed(0)

    head_dim = 4
    base = 10.0
    q = torch.randn(1, 1, 2, head_dim)
    k = torch.randn(1, 1, 2, head_dim)
    positions = torch.tensor([[0, 1]])
    rope = RotaryEmbedding(
        head_dim=head_dim,
        max_position_embeddings=4,
        base=base,
    )

    q_rotated, k_rotated = rope(positions, q, k)

    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    angles = torch.outer(positions[0].float(), inv_freq)
    cos = angles.cos().unsqueeze(0).unsqueeze(1)
    sin = angles.sin().unsqueeze(0).unsqueeze(1)

    q_first, q_second = q.float().chunk(2, dim=-1)
    k_first, k_second = k.float().chunk(2, dim=-1)
    expected_q = torch.cat(
        (
            q_first * cos - q_second * sin,
            q_second * cos + q_first * sin,
        ),
        dim=-1,
    )
    expected_k = torch.cat(
        (
            k_first * cos - k_second * sin,
            k_second * cos + k_first * sin,
        ),
        dim=-1,
    )

    assert torch.allclose(q_rotated, expected_q, atol=1e-6, rtol=1e-6)
    assert torch.allclose(k_rotated, expected_k, atol=1e-6, rtol=1e-6)


def test_rope_rejects_invalid_head_dimension_and_positions():
    with pytest.raises(ValueError):
        RotaryEmbedding(head_dim=7)

    rope = RotaryEmbedding(head_dim=8, max_position_embeddings=4)
    q = torch.randn(1, 1, 1, 8)
    k = torch.randn(1, 1, 1, 8)

    with pytest.raises(ValueError):
        rope(torch.tensor([[4]]), q, k)
