"""Single-node tensor-parallel inference engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoTokenizer

from ..config import Qwen3ModelConfig
from ..distributed import (
    ParallelContext,
    destroy_parallel_context,
    init_parallel_context,
)
from ..generation import (
    GreedySampler,
    TensorParallelGreedyGenerator,
)
from ..models.qwen3 import Qwen3TPForCausalLM
from ..weights.loader import load_tp_safetensors_into_model


class TensorParallelEngine:
    """User-facing engine for single-node tensor-parallel inference.

    Every process creates one instance and must call the public generation
    methods. The model forward is executed by all ranks, while rank 0 owns the
    tokenizer and performs greedy sampling. Generated token ids and the stop
    signal are broadcast so all ranks stay in lockstep.

    The first version supports one sequence at a time and uses a replicated
    vocabulary projection (``lm_head``).
    """

    def __init__(
        self,
        model: Qwen3TPForCausalLM,
        tokenizer: Any | None,
        generator: TensorParallelGreedyGenerator,
        parallel_context: ParallelContext,
        max_seq_len: int,
    ) -> None:
        """Create an engine from initialized TP components."""
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

        self.model = model
        self.tokenizer = tokenizer
        self.generator = generator
        self.parallel_context = parallel_context
        self.device = parallel_context.device
        self.max_seq_len = max_seq_len

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        dtype: torch.dtype | None = None,
        max_seq_len: int | None = None,
        backend: str | None = None,
    ) -> "TensorParallelEngine":
        """Build a TP engine from a local Hugging Face-style checkpoint.

        This method must be called by every process launched by ``torchrun``.
        Each rank loads the complete checkpoint on CPU and keeps only its local
        TP shards in the model.

        Args:
            model_path: Local model directory containing ``config.json``,
                tokenizer files, and safetensors weights.
            dtype: Runtime model and KV-cache dtype. If ``None``, retain the
                loader's default dtype.
            max_seq_len: Maximum prompt plus generation length. If ``None``,
                use the model configuration limit.
            backend: Process-group backend. If ``None``, use NCCL on CUDA and
                Gloo on CPU.
        """
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")

        parallel_context = init_parallel_context(backend=backend)

        hf_config = AutoConfig.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
        model_config = Qwen3ModelConfig.from_hf_config(hf_config)

        effective_max_seq_len = (
            model_config.max_position_embeddings
            if max_seq_len is None
            else max_seq_len
        )
        if effective_max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if effective_max_seq_len > model_config.max_position_embeddings:
            raise ValueError(
                "max_seq_len exceeds max_position_embeddings"
            )

        world_size = parallel_context.world_size
        divisibility_checks = (
            (
                "num_attention_heads",
                model_config.num_attention_heads,
            ),
            (
                "num_key_value_heads",
                model_config.num_key_value_heads,
            ),
            ("intermediate_size", model_config.intermediate_size),
        )
        for name, value in divisibility_checks:
            if value % world_size != 0:
                raise ValueError(
                    f"{name} must be divisible by world_size: "
                    f"value={value}, world_size={world_size}"
                )

        model = Qwen3TPForCausalLM(
            **model_config.to_model_kwargs(),
            parallel_context=parallel_context,
        )
        load_tp_safetensors_into_model(
            model,
            model_path,
            parallel_context=parallel_context,
            strict=True,
        )
        if dtype is None:
            model.to(device=parallel_context.device)
        else:
            model.to(device=parallel_context.device, dtype=dtype)
        model.eval()

        # Tokenization is only needed by rank 0. Other ranks receive token ids
        # through _broadcast_input_ids before the model forward.
        tokenizer = None
        if parallel_context.is_main_process:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                use_fast=True,
                trust_remote_code=True,
            )

        generator = TensorParallelGreedyGenerator(
            model=model,
            parallel_context=parallel_context,
            max_seq_len=effective_max_seq_len,
            sampler=GreedySampler(),
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            generator=generator,
            parallel_context=parallel_context,
            max_seq_len=effective_max_seq_len,
        )

    def _broadcast(self, tensor: torch.Tensor) -> torch.Tensor:
        """Broadcast a tensor when this engine has multiple ranks."""
        if self.parallel_context.world_size <= 1:
            return tensor
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "Distributed process group is not initialized"
            )
        dist.broadcast(tensor, src=0)
        return tensor

    def _broadcast_input_ids(
        self,
        input_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        """Broadcast rank 0's token ids to every TP rank."""
        shape = torch.empty(
            (2,),
            dtype=torch.long,
            device=self.device,
        )

        if self.parallel_context.is_main_process:
            if input_ids is None:
                raise ValueError(
                    "rank 0 must provide input_ids for generation"
                )
            if input_ids.ndim != 2:
                raise ValueError(
                    "input_ids must have shape [batch_size, prompt_len]"
                )
            if input_ids.shape[0] != 1:
                raise ValueError(
                    "TensorParallelEngine currently supports batch_size == 1"
                )
            if input_ids.shape[1] <= 0:
                raise ValueError("prompt_len must be positive")
            shape.copy_(
                torch.tensor(
                    input_ids.shape,
                    dtype=torch.long,
                    device=self.device,
                )
            )

        self._broadcast(shape)
        batch_size, prompt_len = (int(value) for value in shape.tolist())
        if batch_size != 1 or prompt_len <= 0:
            raise ValueError(
                "broadcast input_ids must have shape [1, prompt_len]"
            )

        if self.parallel_context.is_main_process:
            assert input_ids is not None
            input_ids = input_ids.to(
                device=self.device,
                dtype=torch.long,
            )
        else:
            input_ids = torch.empty(
                (batch_size, prompt_len),
                dtype=torch.long,
                device=self.device,
            )

        return self._broadcast(input_ids)

    def _broadcast_optional_token_id(
        self,
        token_id: int | None,
    ) -> int | None:
        """Synchronize an optional EOS token id from rank 0."""
        encoded = torch.tensor(
            [-1 if token_id is None else token_id],
            dtype=torch.long,
            device=self.device,
        )
        self._broadcast(encoded)
        value = int(encoded.item())
        return None if value < 0 else value

    def generate_ids(
        self,
        input_ids: torch.Tensor | None,
        max_new_tokens: int = 128,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Generate token ids on all ranks.

        Rank 0 supplies ``input_ids``. Non-main ranks should pass ``None``;
        they receive the prompt through the process group. The returned
        tensor is available on every rank and contains prompt plus completion.
        """
        input_ids = self._broadcast_input_ids(input_ids)
        eos_token_id = self._broadcast_optional_token_id(eos_token_id)
        return self.generator.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )

    def generate(
        self,
        prompt: str | None,
        max_new_tokens: int = 128,
        eos_token_id: int | None = None,
    ) -> list[str] | None:
        """Tokenize and generate text.

        Call this method from every rank. Only rank 0 should provide the
        prompt and receives decoded text; other ranks return ``None`` after
        participating in the same distributed generation steps.
        """
        input_ids = None
        prompt_len = None
        effective_eos_token_id = eos_token_id

        if self.parallel_context.is_main_process:
            if self.tokenizer is None:
                raise RuntimeError("rank 0 tokenizer is not initialized")
            if prompt is None:
                raise ValueError("rank 0 must provide a prompt")
            encoded = self.tokenizer(
                prompt,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"]
            prompt_len = input_ids.shape[1]
            if effective_eos_token_id is None:
                effective_eos_token_id = self.tokenizer.eos_token_id

        output_ids = self.generate_ids(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=effective_eos_token_id,
        )

        if not self.parallel_context.is_main_process:
            return None
        assert self.tokenizer is not None
        assert prompt_len is not None
        completion_ids = output_ids[:, prompt_len:]
        return self.tokenizer.batch_decode(
            completion_ids,
            skip_special_tokens=True,
        )

    def shutdown(self) -> None:
        """Destroy the process group owned by this engine."""
        destroy_parallel_context()
