"""Unit tests for the greedy KV-cache generator."""

import pytest
import torch

from mini_vllm.generation import GreedyGenerator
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


def test_greedy_generator_returns_prompt_and_generated_tokens():
    torch.manual_seed(0)
    generator = GreedyGenerator(make_model(), max_seq_len=8)
    input_ids = torch.tensor([[1, 5, 9]])

    output_ids = generator.generate(
        input_ids,
        max_new_tokens=3,
    )

    assert output_ids.shape == (1, 6)
    assert torch.equal(output_ids[:, :3], input_ids)


def test_greedy_generator_rejects_exceeding_cache_capacity():
    generator = GreedyGenerator(make_model(), max_seq_len=4)

    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        generator.generate(
            torch.tensor([[1, 2, 3]]),
            max_new_tokens=2,
        )
