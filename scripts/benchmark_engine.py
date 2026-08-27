"""Benchmark the single-device mini-vLLM inference path.

Example on the remote GPU server::

    python scripts/benchmark_engine.py \
        --model-path /models/Qwen3-0.6B \
        --device cuda \
        --dtype bfloat16 \
        --max-new-tokens 128

The script reports model-loading time, prefill latency, TTFT, decode latency,
throughput, and peak GPU memory. It measures the current contiguous KV-cache
path directly so that prefill and decode can be reported separately.
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from mini_vllm.engine import LLMEngine


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class RunResult:
    """Timing measurements for one prefill/decode run."""

    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    decode_ms: list[float]
    total_ms: float
    peak_memory_mb: float

    @property
    def decode_steps(self) -> int:
        return len(self.decode_ms)

    @property
    def decode_total_ms(self) -> float:
        return sum(self.decode_ms)


def synchronize(device: torch.device) -> None:
    """Wait for asynchronous GPU work to finish before reading the clock."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarize(values: list[float]) -> str:
    """Format median, mean, minimum, and maximum values."""
    return (
        f"median={statistics.median(values):.2f}ms, "
        f"mean={statistics.mean(values):.2f}ms, "
        f"min={min(values):.2f}ms, max={max(values):.2f}ms"
    )


@torch.inference_mode()
def run_once(
    engine: LLMEngine,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> RunResult:
    """Run one prompt prefill followed by single-token decode steps."""
    device = engine.device
    model = engine.model
    generator = engine.generator
    prompt_tokens = input_ids.shape[1]

    if prompt_tokens + max_new_tokens > engine.max_seq_len:
        raise ValueError(
            "prompt length plus max_new_tokens exceeds engine.max_seq_len"
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    synchronize(device)
    total_start = time.perf_counter()

    # The current Generator owns this helper. We use it here to expose
    # separate prefill/decode measurements without duplicating cache layout.
    kv_caches = generator._allocate_kv_caches(batch_size=1)

    prompt_positions = torch.arange(
        prompt_tokens,
        device=device,
        dtype=torch.long,
    ).unsqueeze(0)

    synchronize(device)
    prefill_start = time.perf_counter()
    logits = model(
        input_ids,
        prompt_positions,
        kv_caches=kv_caches,
    )
    synchronize(device)
    prefill_ms = (time.perf_counter() - prefill_start) * 1000

    # The first generated token is predicted from the last prompt position.
    next_token = generator.sampler.sample(logits[:, -1, :])
    decode_ms: list[float] = []

    # Each remaining token requires one single-token model forward. The
    # position is absolute: prompt_len, prompt_len + 1, ...
    for generated_index in range(1, max_new_tokens):
        position = prompt_tokens + generated_index - 1
        decode_positions = torch.tensor(
            [[position]],
            device=device,
            dtype=torch.long,
        )

        synchronize(device)
        decode_start = time.perf_counter()
        logits = model(
            next_token,
            decode_positions,
            kv_caches=kv_caches,
        )
        synchronize(device)
        decode_ms.append((time.perf_counter() - decode_start) * 1000)

        next_token = generator.sampler.sample(logits[:, -1, :])

    synchronize(device)
    total_ms = (time.perf_counter() - total_start) * 1000

    peak_memory_mb = 0.0
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / 2**20

    return RunResult(
        prompt_tokens=prompt_tokens,
        generated_tokens=max_new_tokens,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        total_ms=total_ms,
        peak_memory_mb=peak_memory_mb,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark mini-vLLM prefill and decode latency"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Local Qwen3 checkpoint directory",
    )
    parser.add_argument(
        "--prompt",
        default="The capital of France is",
        help="Prompt used for the benchmark",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="PyTorch device, for example cuda or cpu",
    )
    parser.add_argument(
        "--dtype",
        choices=sorted(DTYPES),
        default="bfloat16",
        help="Model and KV-cache dtype",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Number of generated tokens used for the benchmark",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="Maximum prompt plus generation length",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of warmup runs excluded from statistics",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=5,
        help="Number of measured runs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    if args.repeat <= 0:
        raise ValueError("--repeat must be positive")

    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]

    load_start = time.perf_counter()
    engine = LLMEngine.from_pretrained(
        args.model_path,
        device=device,
        dtype=dtype,
        max_seq_len=args.max_seq_len,
    )
    synchronize(device)
    load_ms = (time.perf_counter() - load_start) * 1000

    encoded = engine.tokenizer(
        args.prompt,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(
        device=device,
        dtype=torch.long,
    )

    print(f"Model: {args.model_path}")
    print(f"Device: {device}, dtype: {dtype}")
    print(f"Prompt tokens: {input_ids.shape[1]}")
    print(f"Generated tokens: {args.max_new_tokens}")
    print(f"Load time: {load_ms:.2f}ms")

    for _ in range(args.warmup):
        run_once(engine, input_ids, args.max_new_tokens)

    results = [
        run_once(engine, input_ids, args.max_new_tokens)
        for _ in range(args.repeat)
    ]

    prefill_times = [result.prefill_ms for result in results]
    total_times = [result.total_ms for result in results]
    peak_memories = [result.peak_memory_mb for result in results]
    decode_times = [
        time_ms
        for result in results
        for time_ms in result.decode_ms
    ]

    print("\n--- Performance Baseline ---")
    print(f"Prefill: {summarize(prefill_times)}")
    print(
        "TTFT: "
        f"median={statistics.median(prefill_times):.2f}ms "
        "(first token after prompt prefill)"
    )

    if decode_times:
        avg_decode_ms = statistics.mean(decode_times)
        print(f"Decode steps: {summarize(decode_times)}")
        print(f"Decode throughput: {1000 / avg_decode_ms:.2f} tokens/s")
    else:
        print("Decode steps: none (max-new-tokens is 1)")

    median_total_ms = statistics.median(total_times)
    print(f"Total generation: {summarize(total_times)}")
    print(
        "End-to-end throughput: "
        f"{args.max_new_tokens / (median_total_ms / 1000):.2f} tokens/s"
    )
    print(
        "Peak GPU memory: "
        f"median={statistics.median(peak_memories):.2f}MB, "
        f"max={max(peak_memories):.2f}MB"
    )


if __name__ == "__main__":
    main()
