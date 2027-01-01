"""Strict mapping from TensorFlow DimeNet and DimeNet++ release variables."""

from collections.abc import Mapping

import numpy as np
import torch
from torch import nn

from .release import ReleaseEmbedding

_SEGMENTS = {
    "radial_basis": "rbf_layer",
    "embedding_block": "emb_block",
    "message_projection": "dense",
    "interaction_blocks": "int_blocks",
    "radial_projection": "dense_rbf",
    "spherical_projection": "dense_sbf",
    "target_projection": "dense_ji",
    "incoming_projection": "dense_kj",
    "before_skip": "layers_before_skip",
    "after_skip": "layers_after_skip",
    "linear1": "dense_1",
    "linear2": "dense_2",
    "final_projection": "final_before_skip",
    "output_projection": "dense_final",
    "weight": "kernel",
}


def _tensorflow_name(name: str) -> str:
    if name == "embedding_block.atom_embedding.weight":
        return "emb_block/embeddings"
    return "/".join(_SEGMENTS.get(part, part) for part in name.split("."))


def load_release_weights(model: nn.Module, variables: Mapping[str, np.ndarray]) -> int:
    """Load fields from a TensorFlow checkpoint reader, without importing TensorFlow."""
    if not isinstance(getattr(model, "embedding_block", None), ReleaseEmbedding):
        raise ValueError("TensorFlow DimeNet weights require a release model profile")
    source = {
        name.removesuffix("/.ATTRIBUTES/VARIABLE_VALUE"): value
        for name, value in variables.items()
        if name != "_CHECKPOINTABLE_OBJECT_GRAPH"
    }
    required = {_tensorflow_name(name) for name, _ in model.named_parameters()}
    if set(source) != required:
        raise ValueError(
            f"DimeNet release variables mismatch: {sorted(required ^ set(source))}"
        )
    state = model.state_dict()
    for name, parameter in model.named_parameters():
        key = _tensorflow_name(name)
        value = torch.from_numpy(source[key])
        if key.endswith("/kernel"):
            value = value.T
        elif key.endswith("/bilinear"):
            # TF [output, spherical, incoming] -> torch [incoming, spherical, output].
            value = value.permute(2, 1, 0)
        if (
            parameter.shape != value.shape
            or parameter.dtype != value.dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid DimeNet release weight: {key}")
        state[name] = value
    model.load_state_dict(state, strict=True)
    return len(required)
