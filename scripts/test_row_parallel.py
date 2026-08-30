"""Correctness test for :class:`RowParallelLinear`.

Run with two or more processes, for example:

    torchrun --standalone --nproc-per-node=2 \
        scripts/test_row_parallel.py

The test compares Row Parallel output with ``torch.nn.functional.linear``
for both input modes:

* ``input_is_parallel=False``: every rank receives the full input and slices
  the last feature dimension internally.
* ``input_is_parallel=True``: every rank receives its already-sliced input.
"""

from __future__ import annotations

import argparse

import torch
import torch.distributed as dist
import torch.nn.functional as F

from mini_vllm.distributed import (
    destroy_parallel_context,
    init_parallel_context,
)
from mini_vllm.layers.parallel_linear import RowParallelLinear


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check RowParallelLinear against F.linear."
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Distributed backend; defaults to NCCL on CUDA and Gloo on CPU.",
    )
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    context = init_parallel_context(backend=args.backend)

    try:
        if context.world_size < 2:
            raise RuntimeError(
                "Run this test with at least two torchrun processes"
            )

        in_features = 16
        out_features = 7
        batch_shape = (2, 3)

        if in_features % context.world_size != 0:
            raise RuntimeError(
                "The test in_features must be divisible by world_size"
            )

        input_tensor = torch.arange(
            batch_shape[0] * batch_shape[1] * in_features,
            dtype=torch.float32,
            device=context.device,
        ).reshape(*batch_shape, in_features) / 10

        full_weight = torch.arange(
            out_features * in_features,
            dtype=torch.float32,
            device=context.device,
        ).reshape(out_features, in_features) / 17
        full_bias = torch.linspace(
            -0.5,
            0.5,
            out_features,
            dtype=torch.float32,
            device=context.device,
        )

        reference = F.linear(
            input_tensor,
            full_weight,
            full_bias,
        )

        full_input_layer = RowParallelLinear(
            in_features=in_features,
            out_features=out_features,
            world_size=context.world_size,
            rank=context.rank,
            bias=True,
            input_is_parallel=False,
        ).to(context.device)
        full_input_layer.load_weight_shard(full_weight, full_bias)
        full_input_output = full_input_layer(input_tensor)

        start = context.rank * (in_features // context.world_size)
        end = start + (in_features // context.world_size)
        local_input = input_tensor[..., start:end]

        local_input_layer = RowParallelLinear(
            in_features=in_features,
            out_features=out_features,
            world_size=context.world_size,
            rank=context.rank,
            bias=True,
            input_is_parallel=True,
        ).to(context.device)
        local_input_layer.load_weight_shard(full_weight, full_bias)
        local_input_output = local_input_layer(local_input)

        no_bias_layer = RowParallelLinear(
            in_features=in_features,
            out_features=out_features,
            world_size=context.world_size,
            rank=context.rank,
            bias=False,
            input_is_parallel=False,
        ).to(context.device)
        no_bias_layer.load_weight_shard(full_weight)
        no_bias_output = no_bias_layer(input_tensor)
        no_bias_reference = F.linear(
            input_tensor,
            full_weight,
            bias=None,
        )

        errors = torch.tensor(
            [
                (full_input_output - reference).abs().max().item(),
                (local_input_output - reference).abs().max().item(),
                (no_bias_output - no_bias_reference).abs().max().item(),
            ],
            dtype=torch.float32,
            device=context.device,
        )
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)

        checks_passed = (
            torch.allclose(
                full_input_output,
                reference,
                atol=args.atol,
                rtol=args.rtol,
            )
            and torch.allclose(
                local_input_output,
                reference,
                atol=args.atol,
                rtol=args.rtol,
            )
            and torch.allclose(
                no_bias_output,
                no_bias_reference,
                atol=args.atol,
                rtol=args.rtol,
            )
        )

        if not checks_passed:
            raise RuntimeError(
                "RowParallelLinear output does not match F.linear: "
                f"full_input_error={errors[0].item()}, "
                f"local_input_error={errors[1].item()}, "
                f"no_bias_error={errors[2].item()}"
            )

        if context.is_main_process:
            print(
                "RowParallelLinear test passed: "
                f"world_size={context.world_size}, "
                f"full_input_max_error={errors[0].item():.3e}, "
                f"local_input_max_error={errors[1].item():.3e}, "
                f"no_bias_max_error={errors[2].item():.3e}",
                flush=True,
            )
    finally:
        destroy_parallel_context()


if __name__ == "__main__":
    main()
