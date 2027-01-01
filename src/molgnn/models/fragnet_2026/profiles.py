"""Released EXP1s four-graph GAT2 with the scalar FTHead3 configurations."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor

from ...method_profiles import MethodProfile
from .model import FragNet

_FILES = {
    "fragnet/dataset/feature_utils.py": "75a36a7352d4336cb70af584c3eb4ddf5d43834b6092fcdf25c9d4be3f3e8476",
    "fragnet/dataset/features.py": "e80d24fa69725fd4efafa561bb634bfae2eaf4cc563cb35e6ad7471012abcffa",
    "fragnet/dataset/data.py": "6a64fb13b6ef02007b5b6669ae9efe454fe0a37eafb45c9ee944aee058c55823",
    "fragnet/dataset/fragments.py": "e918d3c50e26d5da0bcece770ba6541a9e24b94be25b3212720f9826fc3dbabe",
    "fragnet/dataset/utils.py": "1ee72a2c2805e4131e683db586be2498c783971aaee2a40e6dd78a980ee7787a",
    "fragnet/model/gat/gat2.py": "36fe9fd7e27006d776326d0263a471d5a159232cc03424d454754b1064358ddb",
    "fragnet/model/gat/pretrain_heads.py": "7e77b682df590b4de64bd4a935d39303f8cc64d028c57acec6de34d36aec0abb",
    "fragnet/train/pretrain/pretrain_utils.py": "7ac5805668bf44696a59e01bf2f922d3f5244d93b192c021c0e2b79fab5fb9e6",
    "fragnet/train/pretrain/pretrain_gat2.py": "6c5c039f96acacb94442df7ddd35c6c6d9d6114e6f1064f4a93656860b3837e4",
    "fragnet/train/finetune/finetune_gat2.py": "9abc19cd96fbe6e21c1f865a3ba51c1ccf13b19f41f0d20a6fa13f0d460b318f",
    "fragnet/train/utils.py": "b06da27e7996f340fcfc760181335b52ac12729ed3529a7cc0070ce1220116e5",
    "fragnet/exps/ft/esol/e1pt4.yaml": "94d8114b737b81c71a30eb2307052f40ff977115c64789b84ed7dbb01bb1aae5",
    "fragnet/exps/pt/unimol_exp1s4/config.yaml": "21919c8b768522808457eef77d02ab81957e6c9e8a82b8221a36738fee199fce",
    "fragnet/exps/ft/lipo/fragnet_hpdl_exp1s_pt4_30/config_exp100.yaml": "e14ba8c0aaff763acee373a9e15258d770e5a5b9e01f33ef11ec8fb259940e2e",
}
_PRETRAINED = {
    "unimol_exp1s4": "084ff45ab744d17adc83dacf7ccf7230b515fde62c69ce21638a27a69158bd0b"
}
_UNUSED = {
    "bias",
    "atom_embed",
    "frag_embed",
    "edge_embed",
    "bond_edge_embed",
    "frag_message_mlp",
    "atom_mlp",
    "frag_mlp",
    "edge_attr_bond_embed2",
}


def load_exp1s_state(
    model: FragNet, source: Mapping[str, Tensor], *, encoder_only: bool = False
) -> int:
    """Omit only unused source branches and the superseded head during transfer."""
    local = model.state_dict()
    expected = {key for key in local if not encoder_only or key.startswith("layers.")}
    mapped = {}
    for original, value in source.items():
        if original.startswith("pretrain.layers."):
            key = original.removeprefix("pretrain.")
            if key.split(".")[2] in _UNUSED:
                continue
        elif encoder_only and original.startswith("head."):
            continue
        else:
            key = original.replace("fthead.predictor.", "head_predictor.")
        if key not in expected or key in mapped or not isinstance(value, Tensor):
            raise ValueError(f"Unexpected FragNet checkpoint key {original}")
        if (
            value.shape != local[key].shape
            or value.dtype != local[key].dtype
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid FragNet checkpoint tensor {original}")
        mapped[key] = value
    if expected != mapped.keys():
        raise ValueError(
            f"Incomplete FragNet checkpoint, missing {sorted(expected - mapped.keys())}"
        )
    model.load_state_dict({**local, **mapped}, strict=True)
    return len(mapped)


class ExpFineTune(FragNet):
    directed_connections = True

    def __init__(
        self,
        num_targets: int,
        *,
        emb_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        drop_ratio: float = 0.1,
        head_hidden_dims: Sequence[int] = (128, 1024, 1024, 512),
        initialization: str = "scratch",
        pretrained_checkpoint: str | Path | None = None,
    ) -> None:
        if num_targets != 1 or len(head_hidden_dims) != 4:
            raise ValueError(
                "Released EXP1s FTHead3 requires four hidden layers and one property"
            )
        if initialization not in {"scratch", "pretrained"} or (
            initialization == "pretrained"
        ) != (pretrained_checkpoint is not None):
            raise ValueError(
                "FragNet transfer requires pretrained_checkpoint and initialization=pretrained"
            )
        super().__init__(
            167,
            17,
            1,
            emb_dim,
            num_layers,
            num_heads,
            drop_ratio,
            head_hidden_dims=tuple(head_hidden_dims),
            head_act="relu",
        )
        self.initialization = initialization
        if pretrained_checkpoint is not None:
            if (emb_dim, num_layers, num_heads) != (128, 4, 4):
                raise ValueError(
                    "Released EXP1s weights require a 4-layer, 4-head, width-128 encoder"
                )
            weights = torch.load(
                pretrained_checkpoint, map_location="cpu", weights_only=True
            )
            count = load_exp1s_state(self, weights, encoder_only=True)
            self.checkpoint_info = {"variant": "unimol_exp1s4", "tensor_count": count}


def _profile(dataset: str, pretrained: bool) -> MethodProfile:
    esol = dataset == "esol"
    mode = "pretrained" if pretrained else "scratch"
    config = (
        "esol/e1pt4.yaml"
        if esol
        else "lipo/fragnet_hpdl_exp1s_pt4_30/config_exp100.yaml"
    )
    return MethodProfile(
        name=f"fragnet_exp1s_{dataset}_{mode}_v1",
        parameters={
            "num_layers": 4,
            "emb_dim": 128,
            "num_heads": 4,
            "initialization": mode,
            "drop_ratio": 0.1 if esol else 0.0,
            "head_hidden_dims": [128, 1024, 1024, 512]
            if esol
            else [640, 1408, 1472, 1792],
        },
        fixed_parameters=("initialization", "num_layers", "emb_dim", "num_heads")
        if pretrained
        else ("initialization",),
        training={
            "optimizer": "adam",
            "learning_rate": 1e-4,
            "weight_decay": 0.0,
            "epochs": 10000,
            "batch_size": 16,
            "drop_last": True,
            "patience": 100,
            "scheduler": "none",
            "scheduler_parameters": {},
        },
        tasks={"regression": {"loss": "mse", "target_scaling": False}},
        representation="exp1s_brics_directed_167_17_6",
        graph_transform="fragnet_exp1s",
        required_fields=FragNet.required_batch_fields,
        factory=ExpFineTune,
        source_files=_FILES,
        source=f"FragNet-master fragnet/model/gat/gat2.py + fragnet/exps/ft/{config}",
        checkpoint_hashes=_PRETRAINED if pretrained else {},
        target_execution="independent",
        observed_training_only=True,
        evidence="PINNED_SOURCE_PRESET" if pretrained else "PINNED_COMPONENTS",
        protocol_adaptations=(
            "shared_etkdg_all_atoms_or_supplied_atom_order",
            "shared_validation_and_evaluation_batch_size",
            "exclude_source_parameters_disconnected_from_forward",
            "encoder_only_transfer"
            if pretrained
            else "scratch_instead_of_unimol_exp1s4",
        ),
    )


FRAGNET_PROFILES = tuple(
    _profile(dataset, pretrained)
    for dataset in ("esol", "lipo")
    for pretrained in (True, False)
)
