"""Import the pinned official GROVER base encoder with full tensor coverage."""

from argparse import Namespace
from pathlib import Path

import torch
from torch import Tensor, nn

from ...provenance import file_hash
from .native_layers import EncoderConfig
from .source import BASE_CHECKPOINT_SHA256


def load_pretrained_encoder(
    model: nn.Module, path: str | Path, config: EncoderConfig
) -> dict[str, object]:
    path = Path(path).expanduser().resolve()
    digest = file_hash(path)
    if digest != BASE_CHECKPOINT_SHA256:
        raise ValueError(
            "GROVER checkpoint does not match the pinned official base artifact"
        )
    with torch.serialization.safe_globals([Namespace]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    parameters = vars(checkpoint["args"])
    for name in (
        "hidden_size",
        "depth",
        "num_attn_head",
        "num_mt_block",
        "activation",
        "bias",
        "dense",
        "undirected",
    ):
        if parameters[name] != getattr(config, name):
            raise ValueError(f"GROVER checkpoint configuration mismatch: {name}")
    state = checkpoint["state_dict"]
    target = model.state_dict()
    expected = {name for name in target if name.startswith("grover.")}
    if set(state) != expected:
        raise ValueError("GROVER checkpoint encoder keys differ from this architecture")
    for name in expected:
        value = state[name]
        if (
            not isinstance(value, Tensor)
            or value.shape != target[name].shape
            or value.dtype != target[name].dtype
        ):
            raise ValueError(f"GROVER checkpoint tensor mismatch: {name}")
        if not torch.isfinite(value).all():
            raise ValueError(f"GROVER checkpoint has non-finite values: {name}")
    model.load_state_dict({**target, **state}, strict=True)
    return {
        "sha256": digest,
        "encoder_tensors": len(expected),
        "head": "new_task_heads",
    }
