"""Unit tests for normalization layers."""

import torch

from mini_vllm.layers.norm import RMSNorm


def test_rms_norm_matches_reference_formula():
    torch.manual_seed(0)

    x = torch.randn(2, 3, 4)
    norm = RMSNorm(4, eps=1e-6)

    with torch.no_grad():
        norm.weight.copy_(torch.tensor([1.0, 0.5, 2.0, -1.0]))

    output = norm(x)

    x_fp32 = x.float()
    expected = x_fp32 / torch.sqrt(
        x_fp32.pow(2).mean(dim=-1, keepdim=True) + norm.eps
    )
    expected = expected * norm.weight

    assert torch.allclose(output, expected, atol=1e-6, rtol=1e-5)


def test_rms_norm_preserves_shape_and_dtype():
    x = torch.randn(2, 3, 4, dtype=torch.float32)
    norm = RMSNorm(4)

    output = norm(x)

    assert output.shape == x.shape
    assert output.dtype == x.dtype


def test_rms_norm_zero_input_is_finite():
    x = torch.zeros(2, 4)
    norm = RMSNorm(4)

    output = norm(x)

    assert torch.isfinite(output).all()
    assert torch.equal(output, torch.zeros_like(output))


def test_rms_norm_weight_affects_output():
    x = torch.ones(1, 4)
    norm = RMSNorm(4, eps=1e-6)

    with torch.no_grad():
        norm.weight.fill_(2.0)

    output = norm(x)

    expected = torch.full_like(x, 2.0)
    assert torch.allclose(output, expected, atol=1e-6, rtol=1e-5)


def test_rms_norm_supports_gradient_propagation():
    x = torch.randn(2, 4, requires_grad=True)
    norm = RMSNorm(4)

    loss = norm(x).sum()
    loss.backward()

    assert x.grad is not None
    assert norm.weight.grad is not None
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(norm.weight.grad).all()
