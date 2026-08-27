"""Normalization layers, including RMSNorm."""

import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_type = x.dtype

        x = x.to(torch.float32)
        norm = torch.sqrt(torch.mean(x**2, dim = -1, keepdim = True) + self.eps)
        x = x / norm
        return x.to(in_type) * self.weight
