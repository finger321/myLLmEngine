"""Token selection strategies for autoregressive generation."""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor


class Sampler(ABC):
    """Interface for selecting the next token from model logits."""

    @abstractmethod
    def sample(self, logits: Tensor) -> Tensor:
        """Select one token for every sequence in the batch.

        Args:
            logits: Logits for the current last position with shape
                ``[batch_size, vocab_size]``.

        Returns:
            Token ids with shape ``[batch_size, 1]`` and dtype ``torch.long``.
        """
        raise NotImplementedError


class GreedySampler(Sampler):
    """Select the token with the highest logit for every sequence."""

    def sample(self, logits: Tensor) -> Tensor:
        """Return ``argmax(logits)`` with shape ``[batch_size, 1]``."""
        if logits.ndim != 2:
            raise ValueError(
                "logits must have shape [batch_size, vocab_size]"
            )

        return logits.argmax(dim=-1, keepdim=True)
