"""Correctness test for tensor-parallel KV-cache decoding.

Run this script with two or more processes, for example:

    torchrun --standalone --nproc-per-node=2 \
        scripts/test_tp_kv_cache.py

The test uses a small deterministic model. It compares a dense Qwen3 model
with a tensor-parallel Qwen3 model through one Prefill and several Decode
steps. The dense model stores all KV heads, while every TP rank stores only
its local KV heads.
"""

from __future__ import annotations

import argparse

import torch
import torch.distributed as dist

from mini_vllm.cache import ContiguousKVCache
from mini_vllm.distributed import (
    destroy_parallel_context,
    init_parallel_context,
)
from mini_vllm.models.qwen3 import Qwen3ForCausalLM, Qwen3TPForCausalLM
from mini_vllm.weights.loader import (
    load_state_dict_into_model,
    load_tp_state_dict_into_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check tensor-parallel KV-cache decoding."
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Distributed backend; defaults to NCCL on CUDA and Gloo on CPU.",
    )
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    return parser.parse_args()


def make_deterministic_state_dict(
    model: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    """Create complete, numerically stable checkpoint tensors."""
    state_dict: dict[str, torch.Tensor] = {}
    for index, (key, tensor) in enumerate(model.state_dict().items()):
        if not tensor.is_floating_point():
            state_dict[key] = tensor.clone()
            continue

        if key.endswith("input_layernorm.weight") or key.endswith(
            "post_attention_layernorm.weight"
        ) or key.endswith("q_norm.weight") or key.endswith("k_norm.weight"):
            state_dict[key] = (
                torch.arange(
                    tensor.numel(),
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                .reshape(tensor.shape)
                .mul(0.001)
                .add(0.8 + 0.01 * index)
            )
        else:
            offset = 0.01 * ((index % 7) - 3)
            state_dict[key] = (
                torch.arange(
                    tensor.numel(),
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                .reshape(tensor.shape)
                .mul(0.0001)
                .add(offset)
            )
    return state_dict


def allocate_caches(
    model: torch.nn.Module,
    *,
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
) -> list[ContiguousKVCache]:
    """Allocate dense or TP-local caches based on the model's attention."""
    dtype = next(model.parameters()).dtype
    caches: list[ContiguousKVCache] = []
    for layer in model.model.layers:
        attention = layer.self_attn
        num_kv_heads = getattr(
            attention,
            "num_key_value_heads_per_rank",
            attention.num_key_value_heads,
        )
        caches.append(
            ContiguousKVCache(
                batch_size=batch_size,
                num_kv_heads=num_kv_heads,
                max_seq_len=max_seq_len,
                head_dim=attention.head_dim,
                device=device,
                dtype=dtype,
            )
        )
    return caches


def compare_last_logits(
    actual: torch.Tensor,
    expected: torch.Tensor | None,
    *,
    context,
    atol: float,
    rtol: float,
) -> tuple[float, bool]:
    """Broadcast rank 0's reference logits and compare every TP rank."""
    expected_last = torch.empty_like(actual[:, -1, :])
    if context.is_main_process:
        assert expected is not None
        expected_last.copy_(expected[:, -1, :])
    dist.broadcast(expected_last, src=0)

    error = (actual[:, -1, :] - expected_last).abs().max()
    dist.all_reduce(error, op=dist.ReduceOp.MAX)

    matches = torch.tensor(
        [
            int(
                torch.allclose(
                    actual[:, -1, :],
                    expected_last,
                    atol=atol,
                    rtol=rtol,
                )
            )
        ],
        dtype=torch.int32,
        device=actual.device,
    )
    dist.all_reduce(matches, op=dist.ReduceOp.MIN)
    return error.item(), matches.item() == 1


def main() -> None:
    args = parse_args()
    context = init_parallel_context(backend=args.backend)

    try:
        if context.world_size < 2:
            raise RuntimeError(
                "Run this test with at least two torchrun processes"
            )

        head_dim = 4
        num_attention_heads = 2 * context.world_size
        num_key_value_heads = context.world_size
        hidden_size = num_attention_heads * head_dim
        intermediate_size = context.world_size * 16
        vocab_size = 101
        num_hidden_layers = 2
        prompt_len = 4
        decode_steps = 3
        max_seq_len = prompt_len + decode_steps

        model_kwargs = dict(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            max_position_embeddings=16,
            rms_norm_eps=1e-6,
            bias=False,
            tie_word_embeddings=False,
        )

        # The dense model is also created on non-main ranks temporarily only
        # to obtain the complete checkpoint-shaped state dict. It is moved to
        # the device and executed only on rank 0.
        reference = Qwen3ForCausalLM(**model_kwargs)
        full_state_dict = make_deterministic_state_dict(reference)
        reference_report = load_state_dict_into_model(
            reference,
            full_state_dict,
            strict=True,
        )
        if not reference_report.is_success:
            raise RuntimeError(
                f"Reference state-dict load failed: {reference_report}"
            )

        tp_model = Qwen3TPForCausalLM(
            **model_kwargs,
            parallel_context=context,
        )
        tp_report = load_tp_state_dict_into_model(
            tp_model,
            full_state_dict,
            parallel_context=context,
            strict=True,
        )
        if not tp_report.is_success:
            raise RuntimeError(f"TP state-dict load failed: {tp_report}")

        tp_model.to(device=context.device)
        tp_model.eval()
        if context.is_main_process:
            reference.to(device=context.device)
            reference.eval()
        else:
            # The non-main reference model is no longer needed after loading.
            del reference

        batch_size = 1
        prompt_ids = torch.tensor(
            [[3, 11, 19, 27]],
            dtype=torch.long,
            device=context.device,
        )
        prompt_positions = torch.arange(
            prompt_len,
            dtype=torch.long,
            device=context.device,
        ).unsqueeze(0)
        decode_ids = [37, 43, 59]

        tp_caches = allocate_caches(
            tp_model,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            device=context.device,
        )
        dense_caches = None
        if context.is_main_process:
            dense_caches = allocate_caches(
                reference,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                device=context.device,
            )

        max_error = 0.0
        all_matches = True

        with torch.no_grad():
            tp_logits = tp_model(
                prompt_ids,
                prompt_positions,
                kv_caches=tp_caches,
            )

        dist.barrier()
        dense_logits = None
        if context.is_main_process:
            assert dense_caches is not None
            with torch.no_grad():
                dense_logits = reference(
                    prompt_ids,
                    prompt_positions,
                    kv_caches=dense_caches,
                )

        error, matches = compare_last_logits(
            tp_logits,
            dense_logits,
            context=context,
            atol=args.atol,
            rtol=args.rtol,
        )
        max_error = max(max_error, error)
        all_matches = all_matches and matches

        for step, token_id in enumerate(decode_ids):
            token = torch.tensor(
                [[token_id]],
                dtype=torch.long,
                device=context.device,
            )
            position = torch.tensor(
                [[prompt_len + step]],
                dtype=torch.long,
                device=context.device,
            )

            with torch.no_grad():
                tp_logits = tp_model(
                    token,
                    position,
                    kv_caches=tp_caches,
                )

            dist.barrier()
            dense_logits = None
            if context.is_main_process:
                assert dense_caches is not None
                with torch.no_grad():
                    dense_logits = reference(
                        token,
                        position,
                        kv_caches=dense_caches,
                    )

            error, matches = compare_last_logits(
                tp_logits,
                dense_logits,
                context=context,
                atol=args.atol,
                rtol=args.rtol,
            )
            max_error = max(max_error, error)
            all_matches = all_matches and matches

        expected_cache_len = prompt_len + decode_steps
        local_cache_ok = all(
            cache.seq_len == expected_cache_len for cache in tp_caches
        )
        cache_matches = torch.tensor(
            [int(local_cache_ok)],
            dtype=torch.int32,
            device=context.device,
        )
        dist.all_reduce(cache_matches, op=dist.ReduceOp.MIN)
        all_matches = all_matches and cache_matches.item() == 1

        if not all_matches:
            raise RuntimeError(
                "TP KV-cache outputs do not match the dense reference: "
                f"max_error={max_error:.6e}"
            )

        if context.is_main_process:
            assert dense_caches is not None
            dense_cache_heads = dense_caches[0].num_kv_heads
            tp_cache_heads = tp_caches[0].num_kv_heads
            print(
                "Tensor-parallel KV-cache test passed: "
                f"world_size={context.world_size}, "
                f"dense_kv_heads={dense_cache_heads}, "
                f"local_kv_heads={tp_cache_heads}, "
                f"steps={1 + decode_steps}, "
                f"max_error={max_error:.3e}",
                flush=True,
            )
    finally:
        destroy_parallel_context()


if __name__ == "__main__":
    main()
