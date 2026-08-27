"""Generation-loop interface and greedy KV-cache generator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

import torch
from torch import Tensor, nn

from ..cache import ContiguousKVCache
from ..models.qwen3 import Qwen3ForCausalLM
from .sampler import GreedySampler, Sampler


class Generator(ABC):
    """Interface for autoregressive generation with a model and sampler.

    The generator is responsible for the logical generation flow:

    ``Prefill -> Decode -> Sample -> Stop``

    It should not own tokenizer loading, model-weight loading, request
    scheduling, or distributed process management. Those responsibilities
    belong to the engine and worker layers.
    """

    def __init__(
        self,
        model: nn.Module,
        sampler: Sampler,
        max_seq_len: int,
    ) -> None:
        """Configure the generation component."""
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

        self.model = model
        self.sampler = sampler
        self.max_seq_len = max_seq_len

    @abstractmethod
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> Tensor:
        """Generate tokens and return prompt plus generated token ids."""
        raise NotImplementedError

    def stream(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> Iterator[Tensor]:
        """Stream generated token ids one decoding step at a time."""
        raise NotImplementedError


class GreedyGenerator(Generator):
    """Single-sequence greedy generator using a contiguous KV cache.

    The current implementation intentionally supports ``batch_size == 1``.
    It performs one full prompt prefill, then feeds one generated token per
    decode step.
    """

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        max_seq_len: int,
        sampler: Sampler | None = None,
    ) -> None:
        super().__init__(
            model=model,
            sampler=sampler or GreedySampler(),
            max_seq_len=max_seq_len,
        )

        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

    def _allocate_kv_caches(
        self,
        batch_size: int,
    ) -> list[ContiguousKVCache]:
        """Allocate one contiguous cache for every decoder layer."""
        return [
            ContiguousKVCache(
                batch_size=batch_size,
                num_kv_heads=layer.self_attn.num_key_value_heads,
                max_seq_len=self.max_seq_len,
                head_dim=layer.self_attn.head_dim,
                device=self.device,
                dtype=self.dtype,
            )
            for layer in self.model.model.layers
        ]

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> Tensor:
        """Generate tokens with greedy sampling and KV caching."""
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch_size, prompt_len]"
            )

        batch_size, prompt_len = input_ids.shape
        if batch_size != 1:
            raise ValueError(
                "GreedyGenerator currently supports batch_size == 1 only"
            )
        if prompt_len <= 0:
            raise ValueError("prompt_len must be positive")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if prompt_len + max_new_tokens > self.max_seq_len:
            raise ValueError(
                "prompt length plus max_new_tokens exceeds max_seq_len"
            )

        input_ids = input_ids.to(
            device=self.device,
            dtype=torch.long,
        )
        generated_ids = input_ids.clone()

        if max_new_tokens == 0:
            return generated_ids

        kv_caches = self._allocate_kv_caches(batch_size)

        # Prefill: compute the complete prompt and fill every layer cache.
        prompt_positions = torch.arange(
            prompt_len,
            device=self.device,
            dtype=torch.long,
        ).unsqueeze(0)
        logits = self.model(
            input_ids,
            prompt_positions,
            kv_caches=kv_caches,
        )

        # Decode: each iteration consumes one token and appends one K/V pair.
        for step in range(max_new_tokens):
            next_token = self.sampler.sample(logits[:, -1, :])
            if next_token.shape != (batch_size, 1):
                raise ValueError(
                    "sampler must return token ids with shape [batch_size, 1]"
                )

            generated_ids = torch.cat(
                [generated_ids, next_token],
                dim=-1,
            )

            if (
                eos_token_id is not None
                and next_token.item() == eos_token_id
            ):
                break

            if step + 1 == max_new_tokens:
                break

            # The generated token is now the input at its absolute position.
            current_position = prompt_len + step
            decode_positions = torch.tensor(
                [[current_position]],
                device=self.device,
                dtype=torch.long,
            )
            logits = self.model(
                next_token,
                decode_positions,
                kv_caches=kv_caches,
            )

        return generated_ids
