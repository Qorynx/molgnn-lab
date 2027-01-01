"""Source parity and executable profile isolation for the first migration wave."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from rdkit import Chem
from source_oracles import (
    assert_source_hashes,
    attentivefp_namespace,
    attentivefp_padded_inputs,
    attentivefp_parameter_mapping,
    chemprop_namespace,
    legacy_root,
)
from torch import nn
from torch_geometric.data import Batch

from molgnn.config import config_from_snapshot, load_config, to_serializable_dict
from molgnn.featurizer import featurize_smiles
from molgnn.method_profiles import LEGACY_PROFILE
from molgnn.methods import resolve_method_manifest
from molgnn.models.attentivefp_2020 import AttentiveFP
from molgnn.models.attentivefp_features import add_attentivefp_features
from molgnn.models.attentivefp_profiles import ATTENTIVEFP_PROFILES
from molgnn.models.dmpnn_2024.features import add_chemprop_features
from molgnn.models.dmpnn_2024.model import DMPNN
from molgnn.models.dmpnn_2024.profiles import DMPNN_PROFILES
from molgnn.models.registration import register_builtin_models
from molgnn.recipes import build_optimizer, build_scheduler
from molgnn.registry import BuildContext, get_model_spec
from molgnn.run_contracts import RunnerError
from molgnn.run_preparation import _resolve_model_plan
from molgnn.transforms import register_builtin_transforms

SMILES = (
    "CCO",
    "C(C)(N)O",
    "[He]",
    "c1ccccc1",
    "F/C=C/F",
    "C[C@H](O)F",
    "[NH4+]",
    "CC.[Na+]",
    "[CH3]",
)


@pytest.fixture(scope="module", autouse=True)
def runtime():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    register_builtin_models()
    register_builtin_transforms()
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def chemprop():
    root = legacy_root() / "chemprop-main"
    assert_source_hashes(root, DMPNN_PROFILES[0])
    return chemprop_namespace(root)


@pytest.fixture(scope="module")
def attentivefp():
    root = legacy_root() / "AttentiveFP-master"
    for profile in ATTENTIVEFP_PROFILES:
        assert_source_hashes(root, profile)
    return attentivefp_namespace(root)


def _samples(transform):
    return [
        transform(
            featurize_smiles(smiles, targets=[0.5], target_mask=[True], sample_id=index)
        )
        for index, smiles in enumerate(SMILES)
    ]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_chemprop_native_features_match_actual_source(chemprop, version):
    atom_encoder = getattr(chemprop["MultiHotAtomFeaturizer"], version)()
    bond_encoder = chemprop["MultiHotBondFeaturizer"]()
    for sample in _samples(lambda graph: add_chemprop_features(graph, version=version)):
        mol = Chem.MolFromSmiles(sample.smiles)
        expected_atoms = torch.tensor(
            np.array([atom_encoder(atom) for atom in mol.GetAtoms()]),
            dtype=torch.float32,
        )
        expected_bonds = torch.tensor(
            np.array(
                [
                    bond_encoder(mol.GetBondBetweenAtoms(*pair))
                    for pair in sample.edge_index.t().tolist()
                ]
            ),
            dtype=torch.float32,
        ).reshape(-1, 14)
        torch.testing.assert_close(sample.dmpnn_x, expected_atoms, rtol=0, atol=0)
        torch.testing.assert_close(
            sample.dmpnn_edge_attr, expected_bonds, rtol=0, atol=0
        )


def test_attentivefp_native_features_match_actual_source(attentivefp):
    for sample in _samples(add_attentivefp_features):
        mol = Chem.MolFromSmiles(sample.smiles)
        expected = torch.tensor(
            np.array([attentivefp["atom_features"](atom) for atom in mol.GetAtoms()]),
            dtype=torch.float32,
        )
        bonds = torch.tensor(
            np.array(
                [
                    attentivefp["bond_features"](mol.GetBondBetweenAtoms(*pair))
                    for pair in sample.edge_index.t().tolist()
                ]
            ),
            dtype=torch.float32,
        ).reshape(-1, 10)
        torch.testing.assert_close(sample.attentivefp_x, expected, rtol=0, atol=0)
        torch.testing.assert_close(sample.attentivefp_edge_attr, bonds, rtol=0, atol=0)


@pytest.mark.parametrize(
    "version,dropout,training",
    [("v2", 0.0, False), ("v1", 0.0, False), ("v2", 0.2, True)],
)
def test_dmpnn_source_outputs_gradients_and_adam_step(
    chemprop, version, dropout, training
):
    torch.manual_seed(43)
    samples = _samples(lambda graph: add_chemprop_features(graph, version=version))
    batch = Batch.from_data_list(samples)
    local = DMPNN(153, 14, feature_profile=version, aggregation="norm", dropout=dropout)
    reference = nn.ModuleDict(
        {
            "mp": chemprop["BondMessagePassing"](d_v=local.atom_dim, dropout=dropout),
            "agg": chemprop["NormAggregation"](),
            "ffn": chemprop["MLP"].build(300, 1, dropout=dropout),
        }
    )
    mapping = {
        name: (
            f"ffn.{name.split('.')[1]}.0.{name.split('.')[-1]}"
            if name.startswith("ffn_layers.0")
            else f"ffn.{name.split('.')[1]}.2.{name.split('.')[-1]}"
            if name.startswith("ffn_layers.")
            else f"mp.{name}"
        )
        for name in local.state_dict()
    }
    reference.load_state_dict(
        {mapping[name]: value for name, value in local.state_dict().items()}
    )
    local.train(training)
    reference.train(training)
    source_batch = SimpleNamespace(
        V=batch.dmpnn_x,
        E=batch.dmpnn_edge_attr,
        edge_index=batch.edge_index,
        rev_edge_index=batch.reverse_edge_index,
    )
    torch.manual_seed(11)
    actual = local(batch)
    torch.manual_seed(11)
    expected = reference["ffn"](
        reference["agg"](reference["mp"](source_batch), batch.batch)
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    actual.square().mean().backward()
    expected.square().mean().backward()
    source_parameters = dict(reference.named_parameters())
    for name, parameter in local.named_parameters():
        torch.testing.assert_close(
            parameter.grad, source_parameters[mapping[name]].grad, rtol=1e-5, atol=1e-7
        )
    torch.optim.Adam(local.parameters(), lr=1e-4).step()
    torch.optim.Adam(reference.parameters(), lr=1e-4).step()
    for name, parameter in local.named_parameters():
        torch.testing.assert_close(
            parameter, source_parameters[mapping[name]], rtol=1e-5, atol=1e-7
        )


@pytest.mark.parametrize("steps", [2, 4])
def test_attentivefp_source_outputs_and_gradients(attentivefp, steps):
    torch.manual_seed(17)
    graphs = _samples(add_attentivefp_features)
    local = AttentiveFP(
        153, 14, feature_profile="native39", num_molecule_layers=steps, dropout=0.0
    )
    reference = attentivefp["Fingerprint"](2, steps, 39, 10, 200, 1, 0.0)
    mapping = attentivefp_parameter_mapping(local)
    reference.load_state_dict(
        {mapping[name]: value for name, value in local.state_dict().items()}
    )
    actual = local(Batch.from_data_list(graphs))
    _, expected = reference(*attentivefp_padded_inputs(graphs))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    actual.square().mean().backward()
    expected.square().mean().backward()
    source_parameters = dict(reference.named_parameters())
    for name, parameter in local.named_parameters():
        torch.testing.assert_close(
            parameter.grad, source_parameters[mapping[name]].grad, rtol=1e-5, atol=1e-6
        )


def _config(tmp_path, **extra):
    raw = {
        "models": ["dmpnn", "attentivefp"],
        "model_overrides": {
            "dmpnn": {"profile": "chemprop_2_2_3_v2"},
            "attentivefp": {"profile": "attentivefp_legacy_lipo"},
        },
        **extra,
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(path)


def test_source_profiles_keep_their_own_parameters_and_training(tmp_path):
    config = _config(tmp_path, training={"device": "cpu"})
    context = BuildContext(153, 14, 1)
    dmpnn = _resolve_model_plan(config, get_model_spec("dmpnn"), context)
    attentivefp = _resolve_model_plan(config, get_model_spec("attentivefp"), context)
    assert dmpnn.parameters["aggregation"] == "norm"
    assert dmpnn.training.learning_rate == 1e-4
    assert dmpnn.training.epochs == 50 and dmpnn.training.patience is None
    assert dmpnn.training.scheduler == "noam"
    assert attentivefp.parameters["num_molecule_layers"] == 4
    assert attentivefp.training.learning_rate == 10**-2.5
    assert attentivefp.training.weight_decay == 1e-5
    assert attentivefp.training.epochs == 800
    assert attentivefp.training.optimizer == dmpnn.training.optimizer == "adam"


def test_update_budget_presets_ignore_implicit_epoch_and_patience_limits(
    tmp_path, capsys
):
    from molgnn.cli import main

    profiles = {
        "hmgnn": "hmgnn_qm9_cli_v1",
        "dimenet": "dimenet_tf2_qm9_v1",
        "dimenet_pp": "dimenet_pp_tf2_qm9_v1",
    }
    _config(
        tmp_path,
        data={"split_seed": 43},
        models=list(profiles),
        model_overrides={
            name: {"profile": profile} for name, profile in profiles.items()
        },
    )
    assert main(["tune", "--config", str(tmp_path / "config.yaml"), "--dry-run"]) == 0
    methods = json.loads(capsys.readouterr().out)["methods"]
    assert methods.keys() == profiles.keys()
    for method in methods.values():
        settings = method["training"]
        assert settings["epochs"] == settings["max_steps"] == 3_000_000
        assert settings["patience"] is None
        assert method["source_deviations"] == {}


def test_explicit_overrides_and_inheritance_are_recorded(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text(
        yaml.safe_dump({"training": {"learning_rate": 0.002}}), encoding="utf-8"
    )
    config = _config(tmp_path, extends="base.yaml", training={"batch_size": 8})
    plan = _resolve_model_plan(
        config, get_model_spec("dmpnn"), BuildContext(153, 14, 1)
    )
    assert plan.training.learning_rate == 0.002
    assert plan.training.batch_size == 8
    assert plan.training.optimizer == "adam"
    serialized = to_serializable_dict(replace(config, training=plan.training))
    manifest = resolve_method_manifest(
        plan.spec, plan.parameters, "canonical_2d_v1", serialized
    )
    assert not manifest["source_preset_unchanged"]
    assert manifest["source_deviations"]["training.learning_rate"] == {
        "source": 1e-4,
        "effective": 0.002,
    }
    restored = config_from_snapshot(serialized)
    assert restored.model.profile == "chemprop_2_2_3_v2"
    assert restored.training.scheduler_parameters == plan.training.scheduler_parameters


def test_noam_schedule_matches_actual_source(tmp_path, chemprop):
    config = _config(tmp_path)
    plan = _resolve_model_plan(
        config, get_model_spec("dmpnn"), BuildContext(153, 14, 1)
    )
    namespace = {}
    path = legacy_root() / "chemprop-main/chemprop/schedulers.py"
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    local_optimizer = build_optimizer(nn.Linear(1, 1), plan.training)
    source_optimizer = torch.optim.Adam(nn.Linear(1, 1).parameters(), lr=1e-4)
    local = build_scheduler(local_optimizer, plan.training, 3)
    source = namespace["build_NoamLike_LRSched"](
        source_optimizer, 6, 144, 1e-4, 1e-3, 1e-4
    )
    for _ in range(155):
        assert local.get_last_lr() == pytest.approx(source.get_last_lr(), rel=1e-13)
        local_optimizer.step()
        source_optimizer.step()
        local.step()
        source.step()


def test_legacy_profile_still_uses_legacy_defaults(tmp_path):
    config = _config(tmp_path, model_overrides={})
    plan = _resolve_model_plan(
        config, get_model_spec("dmpnn"), BuildContext(153, 14, 1)
    )
    assert config.model.profile == LEGACY_PROFILE
    assert plan.parameters["aggregation"] == "mean"
    assert plan.training.optimizer == "adamw"


def _cli_default(path, option):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument" or not any(
            isinstance(arg, ast.Constant) and arg.value == option for arg in node.args
        ):
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        if "default" in keywords:
            return ast.literal_eval(keywords["default"])
        assert ast.literal_eval(keywords["action"]) == "store_true"
        return False
    pytest.fail(f"Missing source argument: {option}")


def test_chemprop_preset_values_are_source_cli_defaults(chemprop):
    root = legacy_root() / "chemprop-main/chemprop/cli"
    profile = DMPNN_PROFILES[0]
    architecture = {
        "hidden_dim": "--message-hidden-dim",
        "depth": "--depth",
        "dropout": "--dropout",
        "bias": "--message-bias",
        "aggregation": "--aggregation",
        "aggregation_norm": "--aggregation-norm",
        "ffn_hidden_dim": "--ffn-hidden-dim",
        "ffn_num_hidden_layers": "--ffn-num-layers",
        "batch_norm": "--batch-norm",
    }
    for key, option in architecture.items():
        value = _cli_default(root / "train.py", option)
        assert profile.parameters[key] == (
            value[0] if isinstance(value, list) else value
        )
    for key, option in {
        "epochs": "--epochs",
        "patience": "--patience",
        "learning_rate": "--init-lr",
    }.items():
        assert profile.training[key] == _cli_default(root / "train.py", option)
    assert profile.training["batch_size"] == _cli_default(
        root / "common.py", "--batch-size"
    )
    for key, option in {
        "warmup_epochs": "--warmup-epochs",
        "max_lr": "--max-lr",
        "final_lr": "--final-lr",
    }.items():
        assert profile.training["scheduler_parameters"][key] == _cli_default(
            root / "train.py", option
        )


def test_attentivefp_presets_follow_executed_notebook_values(attentivefp):
    root = legacy_root() / "AttentiveFP-master"
    for profile in ATTENTIVEFP_PROFILES:
        notebook = next(
            path for path in profile.source_files if path.endswith(".ipynb")
        )
        cells = json.loads((root / notebook).read_text(encoding="utf-8"))["cells"]
        sources = [
            "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
        ]
        parameters = next(
            source
            for source in sources
            if "fingerprint_dim =" in source and "learning_rate =" in source
        )
        values = {}
        names = {
            "fingerprint_dim",
            "p_dropout",
            "radius",
            "T",
            "learning_rate",
            "weight_decay",
            "batch_size",
            "epochs",
            "per_task_output_units_num",
        }
        for node in ast.parse(parameters).body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                name = node.targets[0].id
                if name in names:
                    values[name] = ast.literal_eval(node.value)
        for key, name in {
            "hidden_dim": "fingerprint_dim",
            "dropout": "p_dropout",
            "num_atom_layers": "radius",
            "num_molecule_layers": "T",
        }.items():
            assert profile.parameters[key] == values[name]
        assert profile.training["learning_rate"] == 10 ** -values["learning_rate"]
        assert profile.training["weight_decay"] == 10 ** -values["weight_decay"]
        assert profile.training["batch_size"] == values["batch_size"]
        if profile.parameters["head_type"] == "single":
            # The regression notebooks declare 200 but execute range(800).
            assert any("for epoch in range(800):" in source for source in sources)
        else:
            assert values["per_task_output_units_num"] == 2
            assert values["epochs"] == 800
            assert any("for epoch in range(epochs):" in source for source in sources)
        assert profile.training["epochs"] == 800


def test_regression_source_profile_rejects_classification(tmp_path):
    config = _config(tmp_path)
    config = replace(config, task=replace(config.task, type="binary_classification"))
    with pytest.raises(RunnerError, match="supports task type"):
        _resolve_model_plan(
            config, get_model_spec("attentivefp"), BuildContext(153, 14, 2)
        )
