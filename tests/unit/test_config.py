"""Unit tests for model configuration adaptation."""

import pytest

from mini_vllm.config import Qwen3ModelConfig


def make_config_dict():
    return {
        "vocab_size": 100,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "rope_parameters": {"rope_theta": 1000000.0},
        "rms_norm_eps": 1e-6,
        "attention_bias": False,
        "tie_word_embeddings": True,
    }


def test_from_dict_reads_qwen3_fields():
    config = Qwen3ModelConfig.from_dict(make_config_dict())

    assert config.vocab_size == 100
    assert config.head_dim == 8
    assert config.num_key_value_heads == 2
    assert config.rope_theta == 1000000.0
    assert config.tie_word_embeddings is True


def test_to_model_kwargs_maps_attention_bias_to_bias():
    config = Qwen3ModelConfig.from_dict(make_config_dict())

    kwargs = config.to_model_kwargs()

    assert kwargs["bias"] is False
    assert "attention_bias" not in kwargs
    assert kwargs["tie_word_embeddings"] is True


def test_invalid_gqa_configuration_is_rejected():
    values = make_config_dict()
    values["num_attention_heads"] = 3
    values["num_key_value_heads"] = 2

    with pytest.raises(ValueError):
        Qwen3ModelConfig.from_dict(values)
