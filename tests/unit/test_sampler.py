"""Unit tests for token samplers."""

import pytest
import torch

from mini_vllm.generation import GreedySampler


def test_greedy_sampler_selects_highest_logit():
    logits = torch.tensor(
        [
            [0.1, 2.0, 0.3, -1.0],
            [4.0, 1.0, 7.0, 2.0],
        ]
    )

    token_ids = GreedySampler().sample(logits)

    assert token_ids.dtype == torch.long
    assert token_ids.shape == (2, 1)
    assert torch.equal(token_ids, torch.tensor([[1], [2]]))


def test_greedy_sampler_rejects_sequence_logits():
    with pytest.raises(ValueError, match="batch_size, vocab_size"):
        GreedySampler().sample(torch.randn(1, 3, 8))
