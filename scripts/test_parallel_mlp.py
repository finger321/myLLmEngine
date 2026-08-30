"""Correctness test for a tensor-parallel SwiGLU MLP.

Run with two or more processes, for example:

    torchrun --standalone --nproc-per-node=2 \
        scripts/test_parallel_mlp.py

The test directly exercises ``TensorParallelSwiGLUFFN``. Its parallel path is:

    Column(gate) -> SiLU -> multiply <- Column(up) -> Row(down)

The reference path performs the same computation with complete weights on
every rank and uses ordinary ``torch.nn.functional.linear`` calls.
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
from mini_vllm.layers.mlp import TensorParallelSwiGLUFFN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check a tensor-parallel SwiGLU MLP against a reference."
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

        hidden_size = 8
        intermediate_size = 32
        batch_shape = (2, 3)

        if intermediate_size % context.world_size != 0:
            raise RuntimeError(
                "The test intermediate_size must be divisible by world_size"
            )

        x = torch.arange(
            batch_shape[0] * batch_shape[1] * hidden_size,
            dtype=torch.float32,
            device=context.device,
        ).reshape(*batch_shape, hidden_size) / 10

        gate_weight = torch.arange(
            intermediate_size * hidden_size,
            dtype=torch.float32,
            device=context.device,
        ).reshape(intermediate_size, hidden_size) / 31
        gate_bias = torch.linspace(
            -0.25,
            0.25,
            intermediate_size,
            dtype=torch.float32,
            device=context.device,
        )

        up_weight = torch.arange(
            intermediate_size * hidden_size,
            dtype=torch.float32,
            device=context.device,
        ).reshape(intermediate_size, hidden_size) / 29 + 0.1
        up_bias = torch.linspace(
            0.1,
            0.4,
            intermediate_size,
            dtype=torch.float32,
            device=context.device,
        )

        down_weight = torch.arange(
            hidden_size * intermediate_size,
            dtype=torch.float32,
            device=context.device,
        ).reshape(hidden_size, intermediate_size) / 37
        down_bias = torch.linspace(
            -0.1,
            0.1,
            hidden_size,
            dtype=torch.float32,
            device=context.device,
        )

        reference_gate = F.linear(x, gate_weight, gate_bias)
        reference_up = F.linear(x, up_weight, up_bias)
        reference = F.linear(
            F.silu(reference_gate) * reference_up,
            down_weight,
            down_bias,
        )

        tp_mlp = TensorParallelSwiGLUFFN(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            parallel_context=context,
            bias=True,
        ).to(context.device)
        tp_mlp.gate_proj.load_weight_shard(gate_weight, gate_bias)
        tp_mlp.up_proj.load_weight_shard(up_weight, up_bias)
        tp_mlp.down_proj.load_weight_shard(down_weight, down_bias)
        output = tp_mlp(x)

        no_bias_reference = F.linear(
            F.silu(F.linear(x, gate_weight))
            * F.linear(x, up_weight),
            down_weight,
        )
        no_bias_tp_mlp = TensorParallelSwiGLUFFN(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            parallel_context=context,
            bias=False,
        ).to(context.device)
        no_bias_tp_mlp.gate_proj.load_weight_shard(gate_weight)
        no_bias_tp_mlp.up_proj.load_weight_shard(up_weight)
        no_bias_tp_mlp.down_proj.load_weight_shard(down_weight)
        no_bias_output = no_bias_tp_mlp(x)

        error = (output - reference).abs().max().item()
        no_bias_error = (
            no_bias_output - no_bias_reference
        ).abs().max().item()
        error_tensor = torch.tensor(
            [error, no_bias_error],
            dtype=torch.float32,
            device=context.device,
        )
        dist.all_reduce(error_tensor, op=dist.ReduceOp.MAX)

        bias_matches = torch.allclose(
            output,
            reference,
            atol=args.atol,
            rtol=args.rtol,
        )
        no_bias_matches = torch.allclose(
            no_bias_output,
            no_bias_reference,
            atol=args.atol,
            rtol=args.rtol,
        )

        checks_passed = torch.tensor(
            [int(bias_matches and no_bias_matches)],
            dtype=torch.int32,
            device=context.device,
        )
        dist.all_reduce(checks_passed, op=dist.ReduceOp.MIN)

        if checks_passed.item() == 0:
            raise RuntimeError(
                "Tensor-parallel SwiGLU output does not match reference: "
                f"bias_error={error_tensor[0].item()}, "
                f"no_bias_error={error_tensor[1].item()}"
            )

        if context.is_main_process:
            print(
                "Tensor-parallel SwiGLU test passed: "
                f"world_size={context.world_size}, "
                f"bias_max_error={error_tensor[0].item():.3e}, "
                f"no_bias_max_error={error_tensor[1].item():.3e}",
                flush=True,
            )
    finally:
        destroy_parallel_context()


if __name__ == "__main__":
    main()
