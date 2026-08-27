"""Contiguous, preallocated KV-cache implementation."""

from __future__ import annotations

import torch
from torch import Tensor


class ContiguousKVCache:
    """Preallocated KV cache for one transformer layer.

    The storage layout is
    ``[batch_size, num_kv_heads, max_seq_len, head_dim]``.

    The first version assumes that every sequence in the batch advances by
    the same number of tokens. Per-sequence lengths and request reordering
    will be added when batching is implemented.
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        """Create an empty cache for one transformer layer."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if num_kv_heads <= 0:
            raise ValueError("num_kv_heads must be positive")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if head_dim <= 0:
            raise ValueError("head_dim must be positive")

        self._batch_size = batch_size
        self._num_kv_heads = num_kv_heads
        self._max_seq_len = max_seq_len
        self._head_dim = head_dim
        self.dtype = dtype
        self._seq_len = 0

        self.k_cache = torch.empty(
            batch_size,
            num_kv_heads,
            max_seq_len,
            head_dim,
            device=device,
            dtype=dtype,
        )
        self.device = self.k_cache.device
        self.v_cache = torch.empty(
            batch_size,
            num_kv_heads,
            max_seq_len,
            head_dim,
            device=self.device,
            dtype=dtype,
        )

    @property
    def batch_size(self) -> int:
        """Return the number of sequences supported by this cache."""
        return self._batch_size

    @property
    def num_kv_heads(self) -> int:
        """Return the number of key/value heads."""
        return self._num_kv_heads

    @property
    def max_seq_len(self) -> int:
        """Return the maximum number of tokens this cache can hold."""
        return self._max_seq_len

    @property
    def head_dim(self) -> int:
        """Return the dimension of each key/value head."""
        return self._head_dim

    @property
    def seq_len(self) -> int:
        """Return the number of valid tokens currently stored."""
        return self._seq_len

    @property
    def is_full(self) -> bool:
        """Return whether the cache cannot accept more tokens."""
        return self._seq_len >= self._max_seq_len

    def append(
        self,
        key_states: Tensor,
        value_states: Tensor,
    ) -> None:
        """Append new key/value states to the end of the cache.

        Args:
            key_states: New keys with shape
                ``[batch_size, num_kv_heads, new_tokens, head_dim]``.
            value_states: New values with the same shape as ``key_states``.

        Raises:
            ValueError: If tensor shapes, device, or dtype are incompatible,
                or if the cache has insufficient remaining capacity.
        """
        if key_states.ndim != 4 or value_states.ndim != 4:
            raise ValueError(
                "key_states and value_states must have shape "
                "[batch_size, num_kv_heads, new_tokens, head_dim]"
            )
        if key_states.shape != value_states.shape:
            raise ValueError(
                "key_states and value_states must have the same shape"
            )

        expected_shape = (
            self._batch_size,
            self._num_kv_heads,
            key_states.shape[2],
            self._head_dim,
        )
        if key_states.shape != expected_shape:
            raise ValueError(
                "new KV states have incompatible shape: "
                f"expected {expected_shape}, got {tuple(key_states.shape)}"
            )
        for name, states in (
            ("key_states", key_states),
            ("value_states", value_states),
        ):
            if states.device != self.device:
                raise ValueError(
                    f"{name} must be on {self.device}, "
                    f"got {states.device}"
                )
            if states.dtype != self.dtype:
                raise ValueError(
                    f"{name} must use dtype {self.dtype}, "
                    f"got {states.dtype}"
                )

        new_tokens = key_states.shape[2]
        start = self._seq_len
        end = start + new_tokens
        if end > self._max_seq_len:
            raise ValueError(
                f"KV cache capacity exceeded: current_len={start}, "
                f"new_tokens={new_tokens}, max_seq_len={self._max_seq_len}"
            )

        if new_tokens == 0:
            return

        self.k_cache[:, :, start:end, :].copy_(key_states)
        self.v_cache[:, :, start:end, :].copy_(value_states)
        self._seq_len = end

    def get(self) -> tuple[Tensor, Tensor]:
        """Return the valid cached states as views of the storage."""
        return (
            self.k_cache[:, :, :self._seq_len, :],
            self.v_cache[:, :, :self._seq_len, :],
        )

    def reset(self) -> None:
        """Clear the logical contents without reallocating storage."""
        self._seq_len = 0
