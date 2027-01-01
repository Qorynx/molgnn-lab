"""Strict transfer of pinned MolCLR pretrained encoders, without random fallback."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn

from ...provenance import file_hash
from .source import OFFICIAL_WEIGHTS


def load_pretrained_encoder(
    model: nn.Module, path: str | Path, *, variant: str
) -> dict[str, object]:
    checkpoint_path = Path(path).expanduser().resolve()
    digest = file_hash(checkpoint_path)
    if digest != OFFICIAL_WEIGHTS[variant]:
        raise ValueError(
            f"MolCLR {variant} checkpoint does not match the pinned official artifact"
        )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or any(
        not isinstance(value, Tensor) for value in state.values()
    ):
        raise ValueError(
            "MolCLR checkpoint must contain only a tensor state dictionary"
        )
    target = model.state_dict()
    encoder_keys = {name for name in target if not name.startswith("pred_head.")}
    source_keys = {name for name in state if not name.startswith("out_lin.")}
    if source_keys != encoder_keys:
        raise ValueError("MolCLR checkpoint encoder keys differ from this architecture")
    for name in encoder_keys:
        if (
            state[name].shape != target[name].shape
            or state[name].dtype != target[name].dtype
        ):
            raise ValueError(f"MolCLR checkpoint tensor mismatch: {name}")
        if state[name].is_floating_point() and not torch.isfinite(state[name]).all():
            raise ValueError(f"MolCLR checkpoint contains non-finite values: {name}")
    merged = {**target, **{name: state[name] for name in encoder_keys}}
    model.load_state_dict(merged, strict=True)
    return {
        "sha256": digest,
        "variant": variant,
        "encoder_tensors": len(encoder_keys),
        "head": "new_task_head",
    }
