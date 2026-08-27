"""Unit tests for checkpoint loading utilities."""

import json

import torch
from safetensors.torch import save_file
from torch import nn

from mini_vllm.weights.loader import (
    load_safetensors_into_model,
    load_state_dict_into_model,
)


def make_tiny_model() -> nn.Module:
    return nn.Sequential(
        nn.Linear(3, 4),
        nn.Linear(4, 2),
    )


def test_load_state_dict_into_model():
    source = make_tiny_model()
    target = make_tiny_model()

    report = load_state_dict_into_model(
        target,
        source.state_dict(),
    )

    assert report.is_success
    for target_tensor, source_tensor in zip(
        target.parameters(),
        source.parameters(),
    ):
        assert torch.equal(target_tensor, source_tensor)


def test_load_single_safetensors_file(tmp_path):
    source = make_tiny_model()
    checkpoint_path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), str(checkpoint_path))

    target = make_tiny_model()
    report = load_safetensors_into_model(target, checkpoint_path)

    assert report.is_success
    for target_tensor, source_tensor in zip(
        target.parameters(),
        source.parameters(),
    ):
        assert torch.equal(target_tensor, source_tensor)


def test_load_indexed_safetensors_shards(tmp_path):
    source = make_tiny_model()
    state_dict = source.state_dict()
    items = list(state_dict.items())

    shard_names = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    save_file(dict(items[:2]), str(tmp_path / shard_names[0]))
    save_file(dict(items[2:]), str(tmp_path / shard_names[1]))

    index = {
        "weight_map": {
            key: shard_names[0] if index < 2 else shard_names[1]
            for index, (key, _) in enumerate(items)
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(index),
        encoding="utf-8",
    )

    target = make_tiny_model()
    report = load_safetensors_into_model(target, tmp_path)

    assert report.is_success
    for target_tensor, source_tensor in zip(
        target.parameters(),
        source.parameters(),
    ):
        assert torch.equal(target_tensor, source_tensor)
