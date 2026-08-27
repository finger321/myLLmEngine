"""Tests for model-level KV-cache propagation."""

import torch

from mini_vllm.cache import ContiguousKVCache
from mini_vllm.models.qwen3 import Qwen3ForCausalLM


def make_model() -> Qwen3ForCausalLM:
    return Qwen3ForCausalLM(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=16,
    ).eval()


def make_caches(model: Qwen3ForCausalLM, max_seq_len: int):
    return [
        ContiguousKVCache(
            batch_size=1,
            num_kv_heads=layer.self_attn.num_key_value_heads,
            max_seq_len=max_seq_len,
            head_dim=layer.self_attn.head_dim,
            device="cpu",
            dtype=torch.float32,
        )
        for layer in model.model.layers
    ]


def test_model_cached_decode_matches_full_recomputation():
    torch.manual_seed(0)
    model = make_model()
    input_ids = torch.tensor([[3, 7, 11, 13, 17]])
    positions = torch.arange(input_ids.shape[1])

    full_logits = model(input_ids, positions)

    caches = make_caches(model, max_seq_len=8)
    prefix_logits = model(
        input_ids[:, :4],
        positions[:4],
        kv_caches=caches,
    )
    decode_logits = model(
        input_ids[:, 4:],
        positions[4:],
        kv_caches=caches,
    )

    assert torch.allclose(
        prefix_logits,
        full_logits[:, :4],
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.allclose(
        decode_logits,
        full_logits[:, 4:],
        atol=1e-5,
        rtol=1e-5,
    )
    assert all(cache.seq_len == 5 for cache in caches)
