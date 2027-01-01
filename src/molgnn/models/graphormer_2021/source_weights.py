"""Load Fairseq graph-prediction weights after checking the entire transfer."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn


def fairseq_name(name: str) -> str:
    return "encoder." + name.removeprefix("head.")


def load_fairseq_graph(
    model: nn.Module, path: str | Path, *, qm9: bool = False
) -> dict[str, object]:
    payload = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError(
            "Expected Fairseq weights or a checkpoint containing model weights"
        )
    state = payload.get("model", payload)
    if not isinstance(state, Mapping) or not all(isinstance(key, str) for key in state):
        raise ValueError("Invalid Fairseq state dictionary")
    local = model.state_dict()
    loaded = {}
    for name, reference in local.items():
        if qm9 and name.startswith(("proj_out.", "mean", "std")):
            continue
        key = fairseq_name(name)
        source = state.get(key)
        if (
            not isinstance(source, Tensor)
            or source.shape != reference.shape
            or not source.is_floating_point()
        ):
            raise ValueError(f"Missing or incompatible Fairseq tensor {key}")
        value = source.to(reference.dtype)
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite Fairseq weights for {key}")
        loaded[name] = value
    unexpected = set(state) - {fairseq_name(name) for name in loaded}
    ignored = ("encoder.masked_lm_pooler.",)
    if qm9:
        ignored = (
            "encoder.molecule_encoder.atom_proc.",
            "encoder.molecule_encoder.emb_layer_norm.",
            "encoder.lm_head_transform_weight.",
            "encoder.layer_norm.",
            "encoder.embed_out.",
            "encoder.lm_output_learned_bias",
        )
    unknown = sorted(key for key in unexpected if not key.startswith(ignored))
    if unknown:
        raise ValueError(f"Unexpected Fairseq parameters: {unknown[:3]}")
    model.load_state_dict({**local, **loaded}, strict=True)
    return {
        "tensor_count": len(loaded),
        "variant": "fairseq_qm9_backbone" if qm9 else "fairseq_graph_prediction",
    }
