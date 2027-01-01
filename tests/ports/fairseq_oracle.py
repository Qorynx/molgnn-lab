"""Execute the original model code, substituting only CPU Fairseq glue and Win32 integer types."""

import hashlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from molgnn.models.graphormer_2021.profiles import GRAPHORMER_PROFILE
from molgnn.models.transformer_m_2023.profiles import TRANSFORMER_M_PROFILES


class Encoder(nn.Module):
    def __init__(self, dictionary):
        super().__init__()


class EncoderModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def get_targets(self, sample, outputs):
        return sample["target"]


def _register(*args, **options):
    return lambda cls: cls


def _quant_noise(module, probability, block_size):
    assert probability == 0
    return module


def _fairseq(monkeypatch):
    def module(name, **items):
        target = ModuleType(name)
        target.__dict__.update(items)
        monkeypatch.setitem(sys.modules, name, target)
        return target

    utils = module(
        "fairseq.utils",
        safe_hasattr=hasattr,
        get_activation_fn=lambda name: {"gelu": F.gelu, "relu": F.relu}[name],
        softmax=lambda values, dim, onnx_trace=False: F.softmax(
            values, dim, dtype=torch.float32
        ),
    )
    modules = module(
        "fairseq.modules",
        FairseqDropout=lambda p, module_name: nn.Dropout(p),
        LayerNorm=lambda width, export=False: nn.LayerNorm(width),
        LayerDropModuleList=nn.ModuleList,
    )
    module("fairseq.modules.quant_noise", quant_noise=_quant_noise)
    module("fairseq.modules.fairseq_dropout", FairseqDropout=modules.FairseqDropout)
    module("fairseq", modules=modules, utils=utils, metrics=None)
    module("fairseq.dataclass", FairseqDataclass=object)
    module("fairseq.criterions", FairseqCriterion=Encoder, register_criterion=_register)
    module("omegaconf", II=lambda field: False)
    module(
        "fairseq.models",
        FairseqEncoder=Encoder,
        FairseqEncoderModel=EncoderModel,
        register_model=_register,
        register_model_architecture=_register,
    )
    return module


def roots(variant, legacy_source):
    if variant == "graphormer":
        path = os.environ.get("MOLGNN_GRAPHORMER_DATA")
        if not path:
            pytest.skip("Set MOLGNN_GRAPHORMER_DATA to the pinned Graphormer checkout")
        model_dir = Path(
            "artifacts/refactor_fidelity_20261104/remote/microsoft__Graphormer"
        )
        if not model_dir.is_dir():
            model_dir = Path(path)
        for name, digest in GRAPHORMER_PROFILE.source_files.items():
            file = model_dir / name
            if not file.is_file():
                file = Path(path) / name
            assert hashlib.sha256(file.read_bytes()).hexdigest() == digest, name
        return model_dir / "graphormer", Path(path) / "graphormer/data"
    root = legacy_source("Transformer-M", TRANSFORMER_M_PROFILES[0]) / "Transformer-M"
    return root, root / "data"


def model_oracle(variant, root, monkeypatch, source_module, *, modes=".2,.2,.6"):
    module = _fairseq(monkeypatch)
    prefix = f"pinned_{variant}"
    module(prefix, __path__=[])
    module(f"{prefix}.models", __path__=[])
    module(f"{prefix}.pretrain", load_pretrained_model=None)
    graphormer = variant == "graphormer"
    qm9 = variant == "qm9"
    package = f"{prefix}.modules"
    for name in (
        "multihead_attention",
        "graphormer_layers",
        "graphormer_graph_encoder_layer",
        "graphormer_graph_encoder",
        "transformer_m_layers",
        "transformer_m_encoder_layer",
        "transformer_m_encoder",
        "droppath",
    ):
        monkeypatch.delitem(sys.modules, f"{package}.{name}", raising=False)
    source_module(root / "modules/__init__.py", package)
    name = "graphormer" if graphormer else "transformer_m"
    original = source_module(root / f"models/{name}.py", f"{prefix}.models.{name}")
    args = SimpleNamespace(
        num_atoms=4608,
        num_edges=1536,
        num_in_degree=512,
        num_out_degree=512,
        num_spatial=512,
        num_edge_dis=128,
        multi_hop_max_dist=5,
        edge_type="multi_hop",
        max_nodes=128,
        max_positions=512,
        num_classes=1,
        encoder_layers=3,
        encoder_embed_dim=24,
        encoder_ffn_embed_dim=32,
        encoder_attention_heads=4,
        dropout=0.0,
        attention_dropout=0.1,
        act_dropout=0.1,
        droppath_prob=0.0 if qm9 else 0.1,
        add_3d=True,
        no_2d=qm9,
        mode_prob=modes,
        num_3d_bias_kernel=12,
        load_qm9=qm9,
        remove_head=qm9,
        pretrained_model_name="none",
    )
    if graphormer:
        original.graphormer_base_architecture(args)
        return original.GraphormerModel.build_model(args, None), None
    if not qm9:
        original.bert_base_architecture(args)
    criteria = source_module(
        root / "criterions/graph_prediction.py", f"{prefix}.criteria"
    )
    return original.TransformerMModel.build_model(args, None), criteria


def compiled_paths(variant, path, tmp_path, monkeypatch, source_module):
    cython = os.environ.get("MOLGNN_CYTHON")
    if cython:
        monkeypatch.syspath_prepend(str(Path(cython).resolve()))
    pyxbuild = pytest.importorskip("pyximport.pyxbuild")
    path = path.resolve()
    name = f"paths_{variant}"
    src = (path / "algos.pyx").read_text(encoding="utf-8")
    # NumPy int64 and C long have different sizes on Windows. Keep the original loops and sentinels.
    src = src.replace("astype(long,", "astype(numpy.int64,").replace(
        "long", "numpy.int64_t"
    )
    (tmp_path / f"{name}.pyx").write_text(src, encoding="utf-8")
    # Relative extension paths keep MSVC's object file name below MAX_PATH.
    with monkeypatch.context() as build:
        build.chdir(tmp_path)
        library = pyxbuild.pyx_to_dll(
            f"{name}.pyx",
            setup_args={"include_dirs": np.get_include()},
            pyxbuild_dir="build",
        )
        source_module(Path(library).resolve(), name)
    wrapper = (path / "wrapper.py").read_text(encoding="utf-8")
    start = wrapper.index("@torch.jit.script\ndef convert_to_single_emb")
    end = wrapper.index("return item", start) + len("return item")
    functions = (
        f"import torch\nimport numpy as np\nimport {name} as algos\n"
        + wrapper[start:end]
    )
    file = tmp_path / "original_preprocessing.py"
    file.write_text(functions, encoding="utf-8")
    preprocess = source_module(file, "original_preprocessing").preprocess_item
    collate = source_module(path / "collator.py", "original_collator")
    return (
        preprocess,
        collate.collator if variant == "graphormer" else collate.collator_3d,
    )
