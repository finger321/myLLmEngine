"""Safetensors and state-dict loading utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from safetensors.torch import load_file
import torch
from torch import Tensor, nn

from ..distributed import ParallelContext


# The first tensor-parallel model uses the following layout:
#
#   Column parallel: output dimension is sharded on every rank.
#   Row parallel:    input dimension is sharded on every rank.
#
# Embedding, RMSNorm, and lm_head are replicated and therefore do not appear
# in either list.
_TP_COLUMN_WEIGHT_SUFFIXES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
)
_TP_COLUMN_BIAS_SUFFIXES = (
    "q_proj.bias",
    "k_proj.bias",
    "v_proj.bias",
    "gate_proj.bias",
    "up_proj.bias",
)
_TP_ROW_WEIGHT_SUFFIXES = (
    "o_proj.weight",
    "down_proj.weight",
)
_TP_ROW_BIAS_SUFFIXES = (
    "o_proj.bias",
    "down_proj.bias",
)


@dataclass(frozen=True)
class LoadReport:
    """Result of loading a checkpoint into a model."""

    missing_keys: list[str]
    unexpected_keys: list[str]

    @property
    def is_success(self) -> bool:
        """Whether every model/checkpoint key matched."""
        return not self.missing_keys and not self.unexpected_keys


def load_state_dict_into_model(
    model: nn.Module,
    state_dict: Mapping[str, Tensor],
    *,
    strict: bool = True,
) -> LoadReport:
    """Load an in-memory state dict into ``model``.

    The checkpoint parameter names are expected to match
    ``model.state_dict()``. For the current Qwen3 implementation, this means
    loading into ``Qwen3ForCausalLM`` preserves names such as
    ``model.layers.0.self_attn.q_proj.weight`` and ``lm_head.weight``.

    Args:
        model: Target PyTorch module.
        state_dict: Mapping from parameter names to tensors.
        strict: If True, raise an error when keys are missing or unexpected.

    Returns:
        A ``LoadReport`` containing missing and unexpected keys.

    Raises:
        RuntimeError: If ``strict`` is True and the keys do not match.
    """
    incompatible = model.load_state_dict(state_dict, strict=False)
    report = LoadReport(
        missing_keys=list(incompatible.missing_keys),
        unexpected_keys=list(incompatible.unexpected_keys),
    )

    if strict and not report.is_success:
        raise RuntimeError(
            "Checkpoint keys do not match the model. "
            f"Missing keys: {report.missing_keys}; "
            f"Unexpected keys: {report.unexpected_keys}"
        )

    return report


def _shard_tp_tensor(
    key: str,
    tensor: Tensor,
    target_shape: torch.Size,
    *,
    rank: int,
    world_size: int,
) -> Tensor:
    """Convert one complete checkpoint tensor to the local TP shard.

    The target shape comes from the local TP model. It is used both to select
    the correct shard and to catch a checkpoint/model layout mismatch early.
    """
    if key.endswith(_TP_COLUMN_WEIGHT_SUFFIXES):
        #一些合法性检查逻辑
        if tensor.ndim != 2:
            raise ValueError(f"Expected a matrix for TP weight {key}")
        if tensor.shape[0] % world_size != 0:
            raise ValueError(
                f"Output dimension of {key} is not divisible by "
                f"world_size={world_size}: shape={tuple(tensor.shape)}"
            )
        #权重切分逻辑
        shard_size = tensor.shape[0] // world_size
        expected_shape = (shard_size, tensor.shape[1])
        if tuple(target_shape) != expected_shape:
            raise ValueError(
                f"Target shape mismatch for {key}: expected "
                f"{expected_shape}, got {tuple(target_shape)}"
            )
        start = rank * shard_size
        #返回，列并行权重切分(在行这个维度切分)
        return tensor[start:start + shard_size, :]

    if key.endswith(_TP_COLUMN_BIAS_SUFFIXES):#列并行切分bias
        if tensor.ndim != 1:
            raise ValueError(f"Expected a vector for TP bias {key}")
        if tensor.shape[0] % world_size != 0:
            raise ValueError(
                f"Size of {key} is not divisible by world_size={world_size}: "
                f"shape={tuple(tensor.shape)}"
            )
        shard_size = tensor.shape[0] // world_size
        expected_shape = (shard_size,)
        if tuple(target_shape) != expected_shape:
            raise ValueError(
                f"Target shape mismatch for {key}: expected "
                f"{expected_shape}, got {tuple(target_shape)}"
            )
        start = rank * shard_size

        return tensor[start:start + shard_size]

    if key.endswith(_TP_ROW_WEIGHT_SUFFIXES):#行并行切分权重
        if tensor.ndim != 2:
            raise ValueError(f"Expected a matrix for TP weight {key}")
        if tensor.shape[1] % world_size != 0:
            raise ValueError(
                f"Input dimension of {key} is not divisible by "
                f"world_size={world_size}: shape={tuple(tensor.shape)}"
            )
        shard_size = tensor.shape[1] // world_size
        expected_shape = (tensor.shape[0], shard_size)
        if tuple(target_shape) != expected_shape:
            raise ValueError(
                f"Target shape mismatch for {key}: expected "
                f"{expected_shape}, got {tuple(target_shape)}"
            )
        start = rank * shard_size
        return tensor[:, start:start + shard_size]

    if key.endswith(_TP_ROW_BIAS_SUFFIXES):#行并行不需要切分bias
        if tuple(target_shape) != tuple(tensor.shape):
            raise ValueError(
                f"Target shape mismatch for replicated row bias {key}: "
                f"checkpoint={tuple(tensor.shape)}, "
                f"target={tuple(target_shape)}"
            )
        return tensor

    # Embedding, RMSNorm, lm_head, and any future replicated parameters are
    # copied in full on every rank.
    if tuple(target_shape) != tuple(tensor.shape):
        raise ValueError(
            f"Target shape mismatch for replicated parameter {key}: "
            f"checkpoint={tuple(tensor.shape)}, target={tuple(target_shape)}"
        )
    return tensor


def load_tp_state_dict_into_model(
    model: nn.Module,
    state_dict: Mapping[str, Tensor],
    *,
    parallel_context: ParallelContext,
    strict: bool = True,
) -> LoadReport:
    """Load a complete checkpoint into one rank of a TP model.

    The checkpoint contains complete model tensors. This function creates a
    local state dict by slicing the TP projection weights for the current
    rank, while copying replicated parameters in full.

    Args:
        model: Tensor-parallel model, such as ``Qwen3TPForCausalLM``.
        state_dict: Complete checkpoint state dict.
        parallel_context: Current rank and tensor-parallel world size.
        strict: If True, raise an error when keys are missing or unexpected.

    Returns:
        A ``LoadReport`` containing missing and unexpected checkpoint keys.

    Raises:
        ValueError: If a tensor cannot be sharded according to the target
            model shape.
        RuntimeError: If ``strict`` is True and keys do not match.
    """
    if parallel_context.world_size <= 0:
        raise ValueError("parallel world_size must be positive")
    if not 0 <= parallel_context.rank < parallel_context.world_size:
        raise ValueError(
            f"rank must be in [0, {parallel_context.world_size}), "
            f"got {parallel_context.rank}"
        )

    target_state = model.state_dict()
    local_state: dict[str, Tensor] = {}
    unexpected_keys: list[str] = []

    for key, tensor in state_dict.items():
        if key not in target_state:
            unexpected_keys.append(key)
            continue

        local_state[key] = _shard_tp_tensor(
            key,
            tensor,
            target_state[key].shape,
            rank=parallel_context.rank,
            world_size=parallel_context.world_size,
        )

    incompatible = model.load_state_dict(local_state, strict=False)
    missing_keys = list(incompatible.missing_keys)
    # ``unexpected_keys`` is computed against the complete checkpoint rather
    # than the local state dict, because local_state intentionally contains
    # only recognized model keys.
    unexpected_keys.extend(incompatible.unexpected_keys)

    report = LoadReport(
        missing_keys=missing_keys,
        unexpected_keys=unexpected_keys,
    )

    if strict and not report.is_success:
        raise RuntimeError(
            "Checkpoint keys do not match the tensor-parallel model. "
            f"Missing keys: {report.missing_keys}; "
            f"Unexpected keys: {report.unexpected_keys}"
        )

    return report


def _resolve_safetensor_files(checkpoint_path: Path) -> list[Path]:
    """Resolve a checkpoint file or directory into safetensor shards."""
    if checkpoint_path.is_file():
        if checkpoint_path.suffix != ".safetensors":
            raise ValueError(
                "checkpoint file must have a .safetensors extension"
            )
        return [checkpoint_path]

    if not checkpoint_path.is_dir():
        raise FileNotFoundError(
            f"Checkpoint path does not exist: {checkpoint_path}"
        )

    index_path = checkpoint_path / "model.safetensors.index.json"
    if index_path.exists():
        with index_path.open("r", encoding="utf-8") as file:
            index = json.load(file)

        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(
                f"Invalid safetensors index: missing weight_map in {index_path}"
            )

        shard_names = sorted(set(weight_map.values()))
        shard_paths = [checkpoint_path / name for name in shard_names]
        missing_shards = [path for path in shard_paths if not path.exists()]
        if missing_shards:
            raise FileNotFoundError(
                "Missing safetensors shards: "
                + ", ".join(str(path) for path in missing_shards)
            )
        return shard_paths

    single_file = checkpoint_path / "model.safetensors"
    if single_file.exists():
        return [single_file]

    safetensor_files = sorted(checkpoint_path.glob("*.safetensors"))
    if len(safetensor_files) == 1:
        return safetensor_files
    if not safetensor_files:
        raise FileNotFoundError(
            f"No safetensors checkpoint found in {checkpoint_path}"
        )

    raise FileNotFoundError(
        "Multiple safetensors files found without "
        f"model.safetensors.index.json in {checkpoint_path}"
    )


def _load_safetensors_state_dict(
    checkpoint_path: str | Path,
) -> dict[str, Tensor]:
    """Read all safetensor shards into one CPU state dict."""
    checkpoint_path = Path(checkpoint_path)
    shard_paths = _resolve_safetensor_files(checkpoint_path)

    state_dict: dict[str, Tensor] = {}
    for shard_path in shard_paths:
        shard_state = load_file(str(shard_path), device="cpu")
        duplicate_keys = state_dict.keys() & shard_state.keys()
        if duplicate_keys:
            duplicate_names = ", ".join(sorted(duplicate_keys))
            raise ValueError(
                f"Duplicate tensor keys across shards: {duplicate_names}"
            )
        state_dict.update(shard_state)

    return state_dict


def load_safetensors_into_model(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    strict: bool = True,
) -> LoadReport:
    """Load a single-file or sharded safetensors checkpoint.

    All shards are loaded onto CPU first and combined into one state dict.
    This is intentionally simple for M1; a production loader would stream
    shards to reduce peak CPU memory usage.

    Args:
        model: Target PyTorch module, usually ``Qwen3ForCausalLM``.
        checkpoint_path: A ``.safetensors`` file or checkpoint directory.
        strict: If True, raise an error when keys are missing or unexpected.

    Returns:
        A ``LoadReport`` containing missing and unexpected keys.
    """
    state_dict = _load_safetensors_state_dict(checkpoint_path)
    return load_state_dict_into_model(
        model,
        state_dict,
        strict=strict,
    )


def load_tp_safetensors_into_model(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    parallel_context: ParallelContext,
    strict: bool = True,
) -> LoadReport:
    """Load a complete safetensors checkpoint into one TP model rank.

    All checkpoint shards are read onto CPU first. Projection tensors are
    sliced for ``parallel_context.rank`` by
    :func:`load_tp_state_dict_into_model`; replicated tensors are copied in
    full to every rank.

    This intentionally simple implementation lets every rank read the
    checkpoint independently. A later production loader can stream only the
    needed slices or coordinate checkpoint I/O across ranks.

    Args:
        model: Tensor-parallel model, such as ``Qwen3TPForCausalLM``.
        checkpoint_path: A ``.safetensors`` file or checkpoint directory.
        parallel_context: Current tensor-parallel process context.
        strict: If True, raise an error when keys are missing or unexpected.

    Returns:
        A ``LoadReport`` containing missing and unexpected checkpoint keys.
    """
    state_dict = _load_safetensors_state_dict(checkpoint_path)
    return load_tp_state_dict_into_model(
        model,
        state_dict,
        parallel_context=parallel_context,
        strict=strict,
    )
