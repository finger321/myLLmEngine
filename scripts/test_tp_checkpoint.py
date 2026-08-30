"""Compare a TP Qwen3 model with a dense model using a real checkpoint.

Run this script with two or more processes, for example:

    torchrun --standalone --nproc-per-node=2 \
        scripts/test_tp_checkpoint.py /path/to/Qwen3-checkpoint

Every rank loads the tensor-parallel model and its local weight shards. Only
rank 0 loads the complete dense reference model to avoid duplicating the
reference model on every GPU. The test compares logits and the next-token
argmax for one deterministic prompt.

The loader intentionally reads the checkpoint independently on every rank in
this learning-stage implementation. It is correct but not yet optimized for
large production checkpoints.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoConfig

from mini_vllm.config import Qwen3ModelConfig
from mini_vllm.distributed import (
    destroy_parallel_context,
    init_parallel_context,
)
from mini_vllm.models.qwen3 import Qwen3ForCausalLM, Qwen3TPForCausalLM
from mini_vllm.weights.loader import (
    load_safetensors_into_model,
    load_tp_safetensors_into_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare dense and tensor-parallel Qwen3 checkpoints."
    )
    parser.add_argument(
        "model_path",
        type=Path,
        help="Local Hugging Face-style Qwen3 checkpoint directory.",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Distributed backend; defaults to NCCL on CUDA and Gloo on CPU.",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
        help="Runtime dtype used after loading the checkpoint.",
    )
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def main() -> None:
    args = parse_args()
    context = init_parallel_context(backend=args.backend)

    try:
        if context.world_size < 2:
            raise RuntimeError(
                "Run this test with at least two torchrun processes"
            )
        if not args.model_path.exists():
            raise FileNotFoundError(
                f"Model path does not exist: {args.model_path}"
            )

        hf_config = AutoConfig.from_pretrained(
            args.model_path,
            trust_remote_code=True,
        )
        model_config = Qwen3ModelConfig.from_hf_config(hf_config)
        model_kwargs = model_config.to_model_kwargs()

        # Validate TP divisibility before constructing every layer. The
        # current TP implementation shards attention heads and MLP features.
        if model_config.num_attention_heads % context.world_size != 0:
            raise ValueError(
                "num_attention_heads must be divisible by world_size: "
                f"heads={model_config.num_attention_heads}, "
                f"world_size={context.world_size}"
            )
        if model_config.num_key_value_heads % context.world_size != 0:
            raise ValueError(
                "num_key_value_heads must be divisible by world_size: "
                f"kv_heads={model_config.num_key_value_heads}, "
                f"world_size={context.world_size}"
            )
        if model_config.intermediate_size % context.world_size != 0:
            raise ValueError(
                "intermediate_size must be divisible by world_size: "
                f"intermediate_size={model_config.intermediate_size}, "
                f"world_size={context.world_size}"
            )

        runtime_dtype = resolve_dtype(args.dtype)

        tp_model = Qwen3TPForCausalLM(
            **model_kwargs,
            parallel_context=context,
        )
        tp_report = load_tp_safetensors_into_model(
            tp_model,
            args.model_path,
            parallel_context=context,
            strict=True,
        )
        if not tp_report.is_success:
            raise RuntimeError(f"TP checkpoint load failed: {tp_report}")
        tp_model.to(device=context.device, dtype=runtime_dtype)
        tp_model.eval()

        reference = None
        if context.is_main_process:
            reference = Qwen3ForCausalLM(**model_kwargs)
            reference_report = load_safetensors_into_model(
                reference,
                args.model_path,
                strict=True,
            )
            if not reference_report.is_success:
                raise RuntimeError(
                    f"Reference checkpoint load failed: {reference_report}"
                )
            reference.to(device=context.device, dtype=runtime_dtype)
            reference.eval()

        seq_len = min(8, model_config.max_position_embeddings)
        if seq_len <= 0:
            raise ValueError("max_position_embeddings must be positive")
        batch_size = 2
        input_ids = torch.arange(
            batch_size * seq_len,
            dtype=torch.long,
            device=context.device,
        ).reshape(batch_size, seq_len)
        input_ids = input_ids.remainder(model_config.vocab_size)
        positions = torch.arange(
            seq_len,
            dtype=torch.long,
            device=context.device,
        ).unsqueeze(0).expand(batch_size, -1)

        # All ranks must execute the TP forward together because the TP
        # projections contain all-reduce operations.
        with torch.no_grad():
            actual = tp_model(input_ids, positions)

        # Non-main ranks wait while rank 0 evaluates the dense reference. The
        # following broadcasts and reductions then bring all ranks back into
        # the same collective sequence.
        dist.barrier()

        expected_last = torch.empty_like(actual[:, -1, :])
        expected_next = torch.empty(
            batch_size,
            dtype=torch.long,
            device=context.device,
        )

        full_match = 0
        if context.is_main_process:
            assert reference is not None
            with torch.no_grad():
                expected = reference(input_ids, positions)

            full_error = (actual - expected).abs().max()
            full_match = int(
                torch.allclose(
                    actual,
                    expected,
                    atol=args.atol,
                    rtol=args.rtol,
                )
            )
            expected_last.copy_(expected[:, -1, :])
            expected_next.copy_(expected[:, -1, :].argmax(dim=-1))
        else:
            full_error = torch.zeros(
                (), dtype=torch.float32, device=context.device
            )

        dist.broadcast(expected_last, src=0)
        dist.broadcast(expected_next, src=0)

        local_last_error = (actual[:, -1, :] - expected_last).abs().max()
        dist.all_reduce(local_last_error, op=dist.ReduceOp.MAX)
        local_last_match = torch.tensor(
            [
                int(
                    torch.allclose(
                        actual[:, -1, :],
                        expected_last,
                        atol=args.atol,
                        rtol=args.rtol,
                    )
                )
            ],
            dtype=torch.int32,
            device=context.device,
        )
        dist.all_reduce(local_last_match, op=dist.ReduceOp.MIN)

        local_next = actual[:, -1, :].argmax(dim=-1)
        next_match = torch.tensor(
            [int(torch.equal(local_next, expected_next))],
            dtype=torch.int32,
            device=context.device,
        )
        dist.all_reduce(next_match, op=dist.ReduceOp.MIN)

        metrics = torch.tensor(
            [full_match],
            dtype=torch.int32,
            device=context.device,
        )
        dist.broadcast(metrics, src=0)

        all_passed = (
            metrics.item() == 1
            and local_last_match.item() == 1
            and next_match.item() == 1
        )
        if not all_passed:
            raise RuntimeError(
                "TP checkpoint output does not match the dense reference: "
                f"full_error={full_error.item():.6e}, "
                f"last_error={local_last_error.item():.6e}"
            )

        if context.is_main_process:
            print(
                "Real-checkpoint TP Qwen3 test passed: "
                f"world_size={context.world_size}, "
                f"dtype={args.dtype}, "
                f"seq_len={seq_len}, "
                f"full_error={full_error.item():.3e}, "
                f"last_error={local_last_error.item():.3e}, "
                f"next_tokens={expected_next.tolist()}",
                flush=True,
            )
    finally:
        destroy_parallel_context()


if __name__ == "__main__":
    main()
