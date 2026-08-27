"""Unit tests for the contiguous KV cache."""

import pytest
import torch

from mini_vllm.cache import ContiguousKVCache


def make_cache() -> ContiguousKVCache:
    return ContiguousKVCache(
        batch_size=2,
        num_kv_heads=2,
        max_seq_len=5,
        head_dim=4,
        device="cpu",
        dtype=torch.float32,
    )


def test_cache_appends_and_returns_valid_prefix():
    cache = make_cache()
    key_1 = torch.randn(2, 2, 2, 4)
    value_1 = torch.randn(2, 2, 2, 4)
    key_2 = torch.randn(2, 2, 1, 4)
    value_2 = torch.randn(2, 2, 1, 4)

    cache.append(key_1, value_1)
    cache.append(key_2, value_2)
    keys, values = cache.get()

    assert cache.seq_len == 3
    assert keys.shape == (2, 2, 3, 4)
    assert values.shape == (2, 2, 3, 4)
    assert torch.equal(keys, torch.cat((key_1, key_2), dim=2))
    assert torch.equal(values, torch.cat((value_1, value_2), dim=2))


def test_cache_reset_keeps_storage_and_clears_logical_length():
    cache = make_cache()
    storage_ptr = cache.k_cache.data_ptr()
    cache.append(torch.randn(2, 2, 3, 4), torch.randn(2, 2, 3, 4))

    cache.reset()

    keys, values = cache.get()
    assert cache.seq_len == 0
    assert keys.shape == (2, 2, 0, 4)
    assert values.shape == (2, 2, 0, 4)
    assert cache.k_cache.data_ptr() == storage_ptr


def test_cache_rejects_capacity_overflow():
    cache = make_cache()

    with pytest.raises(ValueError, match="capacity exceeded"):
        cache.append(
            torch.randn(2, 2, 6, 4),
            torch.randn(2, 2, 6, 4),
        )


def test_cache_rejects_incompatible_shape():
    cache = make_cache()

    with pytest.raises(ValueError, match="incompatible shape"):
        cache.append(
            torch.randn(2, 3, 1, 4),
            torch.randn(2, 3, 1, 4),
        )
