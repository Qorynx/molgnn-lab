"""Run the upstream CPU modules without the distributed launcher or the compiled extensions."""

import hashlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

from molgnn.models.unimol_2023.profiles import UNIMOL_PROFILES

SOURCE = Path("artifacts/refactor_fidelity_20261104/remote/dptech-corp__Uni-Mol")


def assets():
    location = os.environ.get("MOLGNN_UNIMOL_FILES")
    if not location:
        pytest.skip(
            "Set MOLGNN_UNIMOL_FILES to the pinned Uni-Core and Uni-Mol checkouts"
        )
    return Path(location)


class _Loss(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.args = task.args


def _register(*args):
    return lambda cls: cls


def oracle(monkeypatch, source_module):
    base = assets()
    for name, sha in UNIMOL_PROFILES[0].source_files.items():
        path = base / "Uni-Mol" / name
        if name.startswith("Uni-Core/"):
            path = base / name
        elif name.startswith("unimol/unimol/"):
            path = SOURCE / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name

    def package(name, **members):
        module = ModuleType(name)
        module.__dict__.update(members)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        return module

    def upstream(name):
        return source_module(
            SOURCE / "unimol/unimol" / (name + ".py"), name.replace("/", ".")
        )

    def core(name):
        return source_module(base / "Uni-Core" / (name + ".py"), name.replace("/", "."))

    utils = SimpleNamespace(
        get_activation_fn=lambda name: {"gelu": nn.functional.gelu, "tanh": torch.tanh}[
            name
        ]
    )
    package("unicore", utils=utils, metrics=None)
    package(
        "unicore.models",
        BaseUnicoreModel=nn.Module,
        register_model=_register,
        register_model_architecture=_register,
    )
    package("unicore.losses", UnicoreLoss=_Loss, register_loss=_register)
    package("unicore.losses.cross_entropy", CrossEntropyLoss=_Loss)
    package("unicore.optim", UnicoreOptimizer=object, register_optimizer=_register)
    package("unicore.optim.fused_adam", get_fused_adam_class=lambda: None)
    modules = package("unicore.modules")
    modules.LayerNorm = core("unicore/modules/layer_norm").LayerNorm
    core("unicore/modules/softmax_dropout")
    modules.SelfMultiheadAttention = core(
        "unicore/modules/multihead_attention"
    ).SelfMultiheadAttention
    modules.TransformerEncoderLayer = core(
        "unicore/modules/transformer_encoder_layer"
    ).TransformerEncoderLayer
    modules.init_bert_params = core(
        "unicore/modules/transformer_encoder"
    ).init_bert_params
    data = package("unicore.data", BaseWrapperDataset=torch.utils.data.Dataset)
    data.Dictionary = core("unicore/data/dictionary").Dictionary
    dictionary = data.Dictionary.load(
        str(base / "Uni-Mol/unimol/example_data/molecule/dict.txt")
    )
    dictionary.add_symbol("[MASK]", is_special=True)
    package("models")
    package("data")
    package("losses")
    upstream("models/transformer_encoder_with_pair")
    upstream("data/data_utils")
    return SimpleNamespace(
        dictionary=dictionary,
        model=upstream("models/unimol").UniMolModel,
        loss=upstream("losses/unimol").UniMolLoss,
        reg=upstream("losses/reg_loss"),
        cls=upstream("losses/cross_entropy"),
        masks=upstream("data/mask_points_dataset").MaskPointsDataset,
        optimizer=core("unicore/optim/adam").Adam,
    )


def inputs(batch):
    types, distances = batch.pair_features()
    return {
        "src_tokens": batch.tokens,
        "src_edge_type": types,
        "src_distance": distances,
        "src_coord": batch.positions,
    }


def original(implementation, *, pretrain=True, width=16, heads=4, ffn=32, depth=2):
    args = SimpleNamespace(
        mode="train",
        encoder_layers=depth,
        encoder_embed_dim=width,
        encoder_ffn_embed_dim=ffn,
        encoder_attention_heads=heads,
        dropout=0.1,
        emb_dropout=0.1,
        attention_dropout=0.1,
        classification_head_name="property",
    )
    if pretrain:
        args.masked_token_loss = 1.0
        args.masked_coord_loss = 5.0
        args.masked_dist_loss = 10.0
        args.x_norm_loss = 0.01
        args.delta_pair_repr_norm_loss = 0.01
    return implementation.model(args, implementation.dictionary)
