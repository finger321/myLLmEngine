"""High-level single-device inference engine interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import torch
from torch import Tensor

from ..generation import Generator
from ..models.qwen3 import Qwen3ForCausalLM
from ..config import Qwen3ModelConfig
from transformers import AutoTokenizer
from transformers import AutoConfig
from ..generation import GreedyGenerator, GreedySampler
from ..weights.loader import load_safetensors_into_model
class LLMEngine:
    """User-facing wrapper around tokenizer, model, and generator.

    The engine is responsible for the high-level inference API. Model
    construction, checkpoint loading, and generator creation are kept behind
    :meth:`from_pretrained` so callers do not need to know the internal model
    wiring.

    This first interface targets a single-device engine. Request scheduling,
    continuous batching, tensor parallelism, and multi-node execution will be
    added in later layers without changing the basic text-generation API.
    """

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        tokenizer: Any,
        generator: Generator,
        device: torch.device,
        max_seq_len: int,
    ) -> None:
        """Create an engine from already initialized components."""
        self.model = model
        self.tokenizer = tokenizer
        self.generator = generator
        self.device = torch.device(device)
        self.max_seq_len = max_seq_len

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: torch.device | str = "cuda",
        dtype: torch.dtype | None = None,
        max_seq_len: int | None = None,
    ) -> "LLMEngine":
        """Build an engine from a local Hugging Face-style checkpoint.

        The implementation should perform the following steps:

        1. Load the external model configuration.
        2. Convert it to ``Qwen3ModelConfig``.
        3. Construct ``Qwen3ForCausalLM``.
        4. Load the safetensors checkpoint.
        5. Load the tokenizer.
        6. Construct a ``Generator``.

        Args:
            model_path: Local model directory containing configuration,
                tokenizer files, and safetensors weights.
            device: Target device for model execution.
            dtype: Model and KV-cache dtype. If ``None``, infer it from the
                checkpoint or runtime configuration.
            max_seq_len: Maximum prompt plus generation length. If ``None``,
                use the model configuration limit.
        """
        #1.读取配置，并且更换为Qwen3ModelConfig
        hf_config = AutoConfig.from_pretrained(model_path)

        model_config = Qwen3ModelConfig.from_hf_config(
                            hf_config
                        )
        model = Qwen3ForCausalLM(
            **model_config.to_model_kwargs()
        )

        load_safetensors_into_model(model, model_path)

        model.to(device = device, dtype = dtype)
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            use_fast=True,
            trust_remote_code=True,
        )

        effective_max_seq_len = (
            max_seq_len
            if max_seq_len is not None
            else model_config.max_position_embeddings
        )
        if effective_max_seq_len > model_config.max_position_embeddings:
            raise ValueError(
                "max_seq_len exceeds model max_position_embeddings"
            )
        model.eval()
        generator = GreedyGenerator(
            model,
            max_seq_len=effective_max_seq_len,
            sampler=GreedySampler(),
        )
        return cls(
            model = model,
            tokenizer = tokenizer,
            generator = generator,
            device = device,
            max_seq_len = effective_max_seq_len
            )

    def generate_ids(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 128,
        eos_token_id: int | None = None,
    ) -> Tensor:
        """Generate token ids from already-tokenized input.

        Args:
            input_ids: Prompt token ids with shape
                ``[batch_size, prompt_len]``.
            max_new_tokens: Maximum number of tokens to generate.
            eos_token_id: Optional token id that stops generation.

        Returns:
            Token ids containing the original prompt and generated tokens.
        """

        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id
        return self.generator.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )


    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        eos_token_id: int | None = None,
    ) -> List[str]:
        """Tokenize a prompt, generate a completion, and decode the result."""

        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"]

        prompt_len = input_ids.shape[1]
        output_ids = self.generate_ids(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )

        completion_ids = output_ids[:, prompt_len:]
        return self.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
    