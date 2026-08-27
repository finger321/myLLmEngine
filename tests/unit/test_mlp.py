"""Unit tests for feed-forward layers."""

import torch
import torch.nn.functional as F

from mini_vllm.layers.mlp import SwiGLUFFN


def test_swiglu_matches_reference_formula():
    torch.manual_seed(0)

    x = torch.randn(2, 3, 4)
    mlp = SwiGLUFFN(hidden_size=4, intermediate_size=6)

    output = mlp(x)
    expected = mlp.down_proj(
        F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
    )

    assert output.shape == x.shape
    assert torch.allclose(output, expected, atol=1e-6, rtol=1e-5)


def test_swiglu_supports_flattened_tokens():
    x = torch.randn(5, 4)
    mlp = SwiGLUFFN(hidden_size=4, intermediate_size=8)

    output = mlp(x)

    assert output.shape == x.shape


def test_swiglu_uses_no_bias_by_default():
    mlp = SwiGLUFFN(hidden_size=4, intermediate_size=8)

    assert mlp.gate_proj.bias is None
    assert mlp.up_proj.bias is None
    assert mlp.down_proj.bias is None


def test_swiglu_supports_gradient_propagation():
    x = torch.randn(2, 4, requires_grad=True)
    mlp = SwiGLUFFN(hidden_size=4, intermediate_size=8)

    mlp(x).sum().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert mlp.gate_proj.weight.grad is not None
    assert mlp.up_proj.weight.grad is not None
    assert mlp.down_proj.weight.grad is not None
