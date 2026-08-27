"""Safetensors and state-dict loading utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from safetensors.torch import load_file
from torch import Tensor, nn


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

    return load_state_dict_into_model(
        model,
        state_dict,
        strict=strict,
    )
