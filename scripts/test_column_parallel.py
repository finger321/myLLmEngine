"""Correctness test for :class:`ColumnParallelLinear`.

Run with two or more processes, for example:

    torchrun --standalone --nproc-per-node=2 \
        scripts/test_column_parallel.py

Every rank receives the same input and full reference weight. The layer only
loads the output shard owned by that rank. The test checks both local output
plus an explicit all-gather and the layer's ``gather_output=True`` path.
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
from mini_vllm.layers.parallel_linear import ColumnParallelLinear


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check ColumnParallelLinear against F.linear."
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

        in_features = 5
        out_features = 16
        batch_shape = (2, 3)

        if out_features % context.world_size != 0:
            raise RuntimeError(
                "The test out_features must be divisible by world_size"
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

        local_layer = ColumnParallelLinear(
            in_features=in_features,
            out_features=out_features,
            world_size=context.world_size,
            rank=context.rank,
            bias=True,
            gather_output=False,
        ).to(context.device)
        local_layer.load_weight_shard(full_weight, full_bias)
        local_output = local_layer(input_tensor)

        expected_local_features = out_features // context.world_size
        if local_output.shape[-1] != expected_local_features:
            raise RuntimeError(
                "Unexpected local output shape: "
                f"expected last dimension {expected_local_features}, "
                f"got {local_output.shape[-1]}"
            )

        local_outputs = [
            torch.empty_like(local_output)
            for _ in range(context.world_size)
        ]
        dist.all_gather(local_outputs, local_output)
        reconstructed = torch.cat(local_outputs, dim=-1)

        gathered_layer = ColumnParallelLinear(
            in_features=in_features,
            out_features=out_features,
            world_size=context.world_size,
            rank=context.rank,
            bias=True,
            gather_output=True,
        ).to(context.device)
        gathered_layer.load_weight_shard(full_weight, full_bias)
        gathered_output = gathered_layer(input_tensor)

        local_error = (reconstructed - reference).abs().max().item()
        gathered_error = (gathered_output - reference).abs().max().item()

        errors = torch.tensor(
            [local_error, gathered_error],
            dtype=torch.float32,
            device=context.device,
        )
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)

        if not torch.allclose(
            reconstructed,
            reference,
            atol=args.atol,
            rtol=args.rtol,
        ) or not torch.allclose(
            gathered_output,
            reference,
            atol=args.atol,
            rtol=args.rtol,
        ):
            raise RuntimeError(
                "ColumnParallelLinear output does not match F.linear: "
                f"local max error={errors[0].item()}, "
                f"gathered max error={errors[1].item()}"
            )

        if context.is_main_process:
            print(
                "ColumnParallelLinear test passed: "
                f"world_size={context.world_size}, "
                f"local_max_error={errors[0].item():.3e}, "
                f"gathered_max_error={errors[1].item():.3e}",
                flush=True,
            )
    finally:
        destroy_parallel_context()


if __name__ == "__main__":
    main()
