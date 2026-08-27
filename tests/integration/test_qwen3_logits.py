"""Integration tests comparing mini-vLLM logits with Hugging Face.

Run this test on a machine containing a local Qwen3 checkpoint::

    $env:MINI_VLLM_MODEL_PATH = "D:\\models\\Qwen3-0.6B"
    pytest tests/integration/test_qwen3_logits.py -q

The test is skipped when ``MINI_VLLM_MODEL_PATH`` is not set, so the normal
unit-test suite does not require a large model checkpoint.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")

from transformers import AutoConfig, AutoModelForCausalLM

from mini_vllm.config import Qwen3ModelConfig
from mini_vllm.models.qwen3 import Qwen3ForCausalLM
from mini_vllm.weights.loader import load_safetensors_into_model


@dataclass
class ModelBundle:
    mini_model: Qwen3ForCausalLM
    hf_model: torch.nn.Module
    config: Qwen3ModelConfig
    device: torch.device
    dtype: torch.dtype


def _get_model_path() -> Path:
    value = os.getenv("MINI_VLLM_MODEL_PATH")
    if not value:
        pytest.skip(
            "Set MINI_VLLM_MODEL_PATH to a local Qwen3 checkpoint directory"
        )

    path = Path(value).expanduser()
    if not path.exists():
        pytest.fail(f"MINI_VLLM_MODEL_PATH does not exist: {path}")
    return path


def _get_device() -> torch.device:
    requested = os.getenv("MINI_VLLM_DEVICE")
    if requested:
        device = torch.device(requested)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda" and not torch.cuda.is_available():
        pytest.skip("MINI_VLLM_DEVICE requests CUDA, but CUDA is unavailable")
    return device


def _get_dtype(device: torch.device) -> torch.dtype:
    name = os.getenv("MINI_VLLM_DTYPE")
    if name is None:
        return torch.bfloat16 if device.type == "cuda" else torch.float32

    supported = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    try:
        return supported[name.lower()]
    except KeyError as exc:
        raise ValueError(
            "MINI_VLLM_DTYPE must be float32, float16, or bfloat16"
        ) from exc


@pytest.fixture(scope="module")
def model_bundle() -> ModelBundle:
    model_path = _get_model_path()
    device = _get_device()
    dtype = _get_dtype(device)

    hf_config = AutoConfig.from_pretrained(
        str(model_path),
        trust_remote_code=True,
    )
    config = Qwen3ModelConfig.from_hf_config(hf_config)

    mini_model = Qwen3ForCausalLM(**config.to_model_kwargs())
    report = load_safetensors_into_model(
        mini_model,
        model_path,
        strict=True,
    )
    assert report.is_success
    mini_model.to(device=device, dtype=dtype)
    mini_model.eval()

    hf_model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        config=hf_config,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    hf_model.to(device)
    hf_model.eval()

    return ModelBundle(
        mini_model=mini_model,
        hf_model=hf_model,
        config=config,
        device=device,
        dtype=dtype,
    )


def test_qwen3_logits_match_hugging_face(model_bundle: ModelBundle):
    """The independent implementation should match HF on the same inputs."""
    batch_size = 2
    seq_len = 8
    generator = torch.Generator(device="cpu").manual_seed(20260826)
    input_ids = torch.randint(
        low=0,
        high=model_bundle.config.vocab_size,
        size=(batch_size, seq_len),
        generator=generator,
        dtype=torch.long,
    ).to(model_bundle.device)
    positions = torch.arange(
        seq_len,
        device=model_bundle.device,
        dtype=torch.long,
    ).unsqueeze(0).expand(batch_size, -1)

    with torch.inference_mode():
        mini_logits = model_bundle.mini_model(input_ids, positions)
        hf_logits = model_bundle.hf_model(
            input_ids=input_ids,
            position_ids=positions,
            use_cache=False,
        ).logits

    mini_logits = mini_logits.float().cpu()
    hf_logits = hf_logits.float().cpu()

    max_abs_error = (mini_logits - hf_logits).abs().max().item()
    max_rel_error = (
        (mini_logits - hf_logits).abs()
        / hf_logits.abs().clamp_min(1e-6)
    ).max().item()

    if model_bundle.dtype == torch.float32:
        atol = float(os.getenv("MINI_VLLM_ATOL", "1e-4"))
        rtol = float(os.getenv("MINI_VLLM_RTOL", "1e-4"))
    else:
        atol = float(os.getenv("MINI_VLLM_ATOL", "2e-1"))
        rtol = float(os.getenv("MINI_VLLM_RTOL", "5e-2"))

    torch.testing.assert_close(
        mini_logits,
        hf_logits,
        atol=atol,
        rtol=rtol,
        msg=(
            f"Qwen3 logits differ: max_abs_error={max_abs_error:.6g}, "
            f"max_rel_error={max_rel_error:.6g}"
        ),
    )
