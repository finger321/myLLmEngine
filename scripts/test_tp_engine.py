"""Smoke test for real tensor-parallel generation.

Run this script with two or more processes, for example:

    torchrun --standalone --nproc-per-node=2 \
        scripts/test_tp_engine.py /path/to/Qwen3-checkpoint

Rank 0 tokenizes the prompt and samples tokens. The engine broadcasts the
prompt, generated tokens, and stop signal so every rank executes the same
Prefill/Decode sequence. The test verifies that every rank returns identical
token ids.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.distributed as dist

from mini_vllm.engine import TensorParallelEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a real tensor-parallel generation smoke test."
    )
    parser.add_argument(
        "model_path",
        type=Path,
        help="Local Hugging Face-style Qwen3 checkpoint directory.",
    )
    parser.add_argument(
        "--prompt",
        default="The capital of France is",
        help="Prompt tokenized by rank 0.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Distributed backend; defaults to NCCL on CUDA and Gloo on CPU.",
    )
    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def main() -> None:
    args = parse_args()
    if args.max_new_tokens < 0:
        raise ValueError("max-new-tokens must be non-negative")

    engine = TensorParallelEngine.from_pretrained(
        args.model_path,
        dtype=resolve_dtype(args.dtype),
        max_seq_len=args.max_seq_len,
        backend=args.backend,
    )

    try:
        context = engine.parallel_context
        if context.world_size < 2:
            raise RuntimeError(
                "Run this test with at least two torchrun processes"
            )

        if context.is_main_process:
            if engine.tokenizer is None:
                raise RuntimeError("rank 0 tokenizer is not initialized")
            encoded = engine.tokenizer(
                args.prompt,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"]
            eos_token_id = engine.tokenizer.eos_token_id
            prompt_len = input_ids.shape[1]
        else:
            input_ids = None
            eos_token_id = None
            prompt_len = None

        generated_ids = engine.generate_ids(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_token_id,
        )

        # Broadcast rank 0's result and compare every rank against it. A
        # checksum alone would not prove that the complete token sequence is
        # identical, so the test compares the actual token tensor.
        expected_ids = torch.empty_like(generated_ids)
        if context.is_main_process:
            expected_ids.copy_(generated_ids)
        dist.broadcast(expected_ids, src=0)

        matches = torch.tensor(
            [int(torch.equal(generated_ids, expected_ids))],
            dtype=torch.int32,
            device=context.device,
        )
        dist.all_reduce(matches, op=dist.ReduceOp.MIN)

        if matches.item() == 0:
            raise RuntimeError(
                "Generated token ids are different across TP ranks"
            )

        if context.is_main_process:
            assert engine.tokenizer is not None
            assert prompt_len is not None
            completion_ids = generated_ids[:, prompt_len:]
            completion = engine.tokenizer.batch_decode(
                completion_ids,
                skip_special_tokens=True,
            )
            print(
                "Tensor-parallel engine test passed: "
                f"world_size={context.world_size}, "
                f"dtype={args.dtype}, "
                f"prompt_tokens={prompt_len}, "
                f"generated_tokens={completion_ids.shape[1]}, "
                f"completion={completion}",
                flush=True,
            )
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
