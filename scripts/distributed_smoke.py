"""Smoke test for the distributed process group and device mapping.

Run on one machine with two GPUs:

    torchrun --standalone --nproc-per-node=2 \
        scripts/distributed_smoke.py

The script intentionally does not load a model. Each rank contributes
``rank + 1`` and an all-reduce should produce the same sum on every rank.
"""

from __future__ import annotations

import argparse

import torch
import torch.distributed as dist

from mini_vllm.distributed import (
    destroy_parallel_context,
    init_parallel_context,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check torchrun, device mapping, and all-reduce."
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Distributed backend; defaults to NCCL on CUDA and Gloo on CPU.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        context = init_parallel_context(backend=args.backend)

        value = torch.tensor(
            [context.rank + 1],
            dtype=torch.float32,
            device=context.device,
        )

        if context.world_size > 1:
            dist.all_reduce(value, op=dist.ReduceOp.SUM)

        expected = context.world_size * (context.world_size + 1) / 2
        actual = value.item()

        if actual != expected:
            raise RuntimeError(
                f"AllReduce check failed on rank {context.rank}: "
                f"expected {expected}, got {actual}"
            )

        print(
            f"rank={context.rank}, "
            f"local_rank={context.local_rank}, "
            f"world_size={context.world_size}, "
            f"device={context.device}, "
            f"backend={context.backend}, "
            f"reduced_value={actual}",
            flush=True,
        )
    finally:
        destroy_parallel_context()


if __name__ == "__main__":
    main()
