"""Correctness test for the tensor-parallel Qwen3 causal language model.

Run this script with two or more processes, for example:

    torchrun --standalone --nproc-per-node=2 \
        scripts/test_tp_causal_lm.py

The test compares complete vocabulary logits from ``Qwen3ForCausalLM`` and
``Qwen3TPForCausalLM``. The TP model uses a replicated LM head in this first
implementation, so every rank should produce the same complete logits as the
reference model.
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.distributed as dist

from mini_vllm.distributed import (
    destroy_parallel_context,
    init_parallel_context,
)
from mini_vllm.models.qwen3 import (
    Qwen3ForCausalLM,
    Qwen3TPForCausalLM,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check a tensor-parallel Qwen3 causal LM."
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="Distributed backend; defaults to NCCL on CUDA and Gloo on CPU.",
    )
    parser.add_argument(
        "--bias",
        action="store_true",
        help="Also test projection bias. Requires TP attention to receive bias.",
    )
    parser.add_argument(
        "--tie-word-embeddings",
        action="store_true",
        help="Share lm_head weights with the token embedding.",
    )
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    return parser.parse_args()


def values(
    shape: tuple[int, ...],
    scale: float,
    offset: float,
    device: torch.device,
) -> torch.Tensor:
    """Create deterministic tensors shared identically by every rank."""
    count = math.prod(shape)
    return (
        torch.arange(count, dtype=torch.float32, device=device)
        .reshape(shape)
        .mul(scale)
        .add(offset)
    )


def copy_weights(
    reference: Qwen3ForCausalLM,
    tp_model: Qwen3TPForCausalLM,
    *,
    vocab_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    bias: bool,
    tie_word_embeddings: bool,
    device: torch.device,
) -> None:
    """Copy complete reference weights and create the TP projection shards."""
    q_out = num_attention_heads * head_dim
    kv_out = num_key_value_heads * head_dim

    embedding = values((vocab_size, hidden_size), 1.0 / 257.0, -0.2, device)
    final_norm = values((hidden_size,), 0.01, 1.1, device)

    with torch.no_grad():
        reference.model.embed_tokens.weight.copy_(embedding)
        reference.model.norm.weight.copy_(final_norm)
        tp_model.model.embed_tokens.weight.copy_(embedding)
        tp_model.model.norm.weight.copy_(final_norm)

    for layer_idx, (reference_layer, tp_layer) in enumerate(
        zip(reference.model.layers, tp_model.model.layers)
    ):
        layer_offset = 0.01 * (layer_idx + 1)
        input_norm = values(
            (hidden_size,), 0.01, 0.8 + layer_offset, device
        )
        post_norm = values(
            (hidden_size,), 0.01, 0.9 + layer_offset, device
        )
        q_norm = values((head_dim,), 0.02, 0.7 + layer_offset, device)
        k_norm = values((head_dim,), 0.02, 0.6 + layer_offset, device)

        q_weight = values(
            (q_out, hidden_size),
            1.0 / (97.0 + layer_idx),
            -0.2 + layer_offset,
            device,
        )
        k_weight = values(
            (kv_out, hidden_size),
            1.0 / (89.0 + layer_idx),
            -0.1 + layer_offset,
            device,
        )
        v_weight = values(
            (kv_out, hidden_size),
            1.0 / (83.0 + layer_idx),
            0.05 + layer_offset,
            device,
        )
        o_weight = values(
            (hidden_size, q_out),
            1.0 / (101.0 + layer_idx),
            -0.15 + layer_offset,
            device,
        )
        gate_weight = values(
            (intermediate_size, hidden_size),
            1.0 / (113.0 + layer_idx),
            -0.1 + layer_offset,
            device,
        )
        up_weight = values(
            (intermediate_size, hidden_size),
            1.0 / (107.0 + layer_idx),
            0.05 + layer_offset,
            device,
        )
        down_weight = values(
            (hidden_size, intermediate_size),
            1.0 / (109.0 + layer_idx),
            -0.05 + layer_offset,
            device,
        )

        q_bias = values((q_out,), 0.001, -0.03, device) if bias else None
        k_bias = values((kv_out,), 0.001, -0.02, device) if bias else None
        v_bias = values((kv_out,), 0.001, 0.01, device) if bias else None
        o_bias = values((hidden_size,), 0.001, -0.01, device) if bias else None
        gate_bias = (
            values((intermediate_size,), 0.001, -0.04, device)
            if bias
            else None
        )
        up_bias = (
            values((intermediate_size,), 0.001, 0.02, device)
            if bias
            else None
        )
        down_bias = (
            values((hidden_size,), 0.001, 0.03, device)
            if bias
            else None
        )

        with torch.no_grad():
            reference_layer.input_layernorm.weight.copy_(input_norm)
            reference_layer.post_attention_layernorm.weight.copy_(post_norm)
            reference_layer.self_attn.q_norm.weight.copy_(q_norm)
            reference_layer.self_attn.k_norm.weight.copy_(k_norm)

            reference_layer.self_attn.q_proj.weight.copy_(q_weight)
            reference_layer.self_attn.k_proj.weight.copy_(k_weight)
            reference_layer.self_attn.v_proj.weight.copy_(v_weight)
            reference_layer.self_attn.o_proj.weight.copy_(o_weight)
            reference_layer.mlp.gate_proj.weight.copy_(gate_weight)
            reference_layer.mlp.up_proj.weight.copy_(up_weight)
            reference_layer.mlp.down_proj.weight.copy_(down_weight)

            if bias:
                assert q_bias is not None
                assert k_bias is not None
                assert v_bias is not None
                assert o_bias is not None
                assert gate_bias is not None
                assert up_bias is not None
                assert down_bias is not None
                reference_layer.self_attn.q_proj.bias.copy_(q_bias)
                reference_layer.self_attn.k_proj.bias.copy_(k_bias)
                reference_layer.self_attn.v_proj.bias.copy_(v_bias)
                reference_layer.self_attn.o_proj.bias.copy_(o_bias)
                reference_layer.mlp.gate_proj.bias.copy_(gate_bias)
                reference_layer.mlp.up_proj.bias.copy_(up_bias)
                reference_layer.mlp.down_proj.bias.copy_(down_bias)

            tp_layer.input_layernorm.weight.copy_(input_norm)
            tp_layer.post_attention_layernorm.weight.copy_(post_norm)
            tp_layer.self_attn.q_norm.weight.copy_(q_norm)
            tp_layer.self_attn.k_norm.weight.copy_(k_norm)

        tp_layer.self_attn.q_proj.load_weight_shard(q_weight, q_bias)
        tp_layer.self_attn.k_proj.load_weight_shard(k_weight, k_bias)
        tp_layer.self_attn.v_proj.load_weight_shard(v_weight, v_bias)
        tp_layer.self_attn.o_proj.load_weight_shard(o_weight, o_bias)
        tp_layer.mlp.gate_proj.load_weight_shard(gate_weight, gate_bias)
        tp_layer.mlp.up_proj.load_weight_shard(up_weight, up_bias)
        tp_layer.mlp.down_proj.load_weight_shard(down_weight, down_bias)

    if not tie_word_embeddings:
        lm_head = values((vocab_size, hidden_size), 1.0 / 211.0, 0.03, device)
        with torch.no_grad():
            reference.lm_head.weight.copy_(lm_head)
            tp_model.lm_head.weight.copy_(lm_head)


def main() -> None:
    args = parse_args()
    context = init_parallel_context(backend=args.backend)

    try:
        if context.world_size < 2:
            raise RuntimeError(
                "Run this test with at least two torchrun processes"
            )

        # Keep two local Q heads and one local KV head on every rank.  This
        # exercises GQA for 2, 4, 8, ... tensor-parallel ranks.
        head_dim = 4
        num_attention_heads = 2 * context.world_size
        num_key_value_heads = context.world_size
        hidden_size = num_attention_heads * head_dim
        intermediate_size = context.world_size * 16
        vocab_size = 97
        num_hidden_layers = 2
        batch_size = 2
        seq_len = 5
        max_position_embeddings = 16
        rms_norm_eps = 1e-6

        reference = Qwen3ForCausalLM(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=rms_norm_eps,
            bias=args.bias,
            tie_word_embeddings=args.tie_word_embeddings,
        ).to(context.device)
        tp_model = Qwen3TPForCausalLM(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            parallel_context=context,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=rms_norm_eps,
            bias=args.bias,
            tie_word_embeddings=args.tie_word_embeddings,
        ).to(context.device)

        copy_weights(
            reference,
            tp_model,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            bias=args.bias,
            tie_word_embeddings=args.tie_word_embeddings,
            device=context.device,
        )
        reference.eval()
        tp_model.eval()

        input_ids = torch.arange(
            batch_size * seq_len,
            dtype=torch.long,
            device=context.device,
        ).reshape(batch_size, seq_len)
        input_ids = input_ids.remainder(vocab_size)
        positions = torch.arange(
            seq_len,
            dtype=torch.long,
            device=context.device,
        ).unsqueeze(0).expand(batch_size, -1)

        with torch.no_grad():
            expected = reference(input_ids, positions)
            actual = tp_model(input_ids, positions)

        max_error = (actual - expected).abs().max()
        dist.all_reduce(max_error, op=dist.ReduceOp.MAX)

        matches = torch.tensor(
            [int(torch.allclose(actual, expected, atol=args.atol, rtol=args.rtol))],
            dtype=torch.int32,
            device=context.device,
        )
        dist.all_reduce(matches, op=dist.ReduceOp.MIN)

        if matches.item() == 0:
            raise RuntimeError(
                "TP causal-LM logits do not match the reference: "
                f"max_error={max_error.item():.6e}"
            )

        expected_next = expected[:, -1, :].argmax(dim=-1)
        actual_next = actual[:, -1, :].argmax(dim=-1)
        if not torch.equal(expected_next, actual_next):
            raise RuntimeError(
                "TP causal-LM next-token argmax does not match the reference"
            )

        if context.is_main_process:
            tie_label = "tied" if args.tie_word_embeddings else "untied"
            bias_label = "with bias" if args.bias else "without bias"
            print(
                "Tensor-parallel Qwen3 causal-LM test passed "
                f"({tie_label}, {bias_label}): "
                f"world_size={context.world_size}, "
                f"max_error={max_error.item():.3e}, "
                f"next_tokens={expected_next.tolist()}",
                flush=True,
            )
    finally:
        destroy_parallel_context()


if __name__ == "__main__":
    main()
