"""Author-code parity at graph, objective, optimizer and benchmark boundaries."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from mvgnn_oracle import (
    descriptor_reference,
    reference_model,
    source_args,
    source_namespace,
)
from rdkit import Chem
from torch import nn
from torch_geometric.data import Batch

from molgnn.cli import main
from molgnn.config import ModelOverrideConfig
from molgnn.featurizer import featurize_smiles
from molgnn.methods import runtime_spec, select_method_profile
from molgnn.models.kpgt_2022.descriptors import (
    _DISTRIBUTION_PARAMETERS,
    RDKIT_2D_DESCRIPTOR_NAMES,
    compute_rdkit2d_normalized,
)
from molgnn.models.mvgnn_2020.features import add_mvgnn_features, padded_graph
from molgnn.models.mvgnn_2020.native import SourceMVGNNcross
from molgnn.models.mvgnn_2020.objective import CrossViewObjective
from molgnn.models.mvgnn_2020.profiles import MVGNN_PROFILES
from molgnn.models.registration import register_builtin_models
from molgnn.moleculenet_smoke import (
    MOLECULENET_DATASETS,
    build_smoke_config,
    write_moleculenet_fixture,
)
from molgnn.recipes import build_optimizer, build_scheduler
from molgnn.registry import BuildContext, build_model, get_model_spec
from molgnn.runner import run_benchmark
from molgnn.tasks import BinaryClassificationTaskAdapter, RegressionTaskAdapter
from molgnn.transforms import register_builtin_transforms

SMILES = (
    "CCO",
    "C(C)(N)O",
    "[He]",
    "c1ccccc1",
    "[O-]C=O",
    "[O-2]",
    "[NH4+]",
    "F/C=C/F",
    "C[C@H](O)F",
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
def source():
    return source_namespace()


def native_batch(smiles=SMILES, descriptors=False):
    return Batch.from_data_list(
        [
            add_mvgnn_features(
                featurize_smiles(
                    value, targets=[0.0] * 3, target_mask=[True] * 3, sample_id=index
                ),
                descriptors=descriptors,
            )
            for index, value in enumerate(smiles)
        ]
    )


def test_all_native_features_and_batch_offsets_match_original(source):
    args = source_args(source, None)
    original = source["BatchMolGraph"](
        [source["MolGraph"](smiles, args) for smiles in SMILES], args
    )
    actual = padded_graph(native_batch())
    for local, name in (
        (actual.atoms, "f_atoms"),
        (actual.bonds, "f_bonds"),
        (actual.a2b, "a2b"),
        (actual.b2a, "b2a"),
        (actual.b2revb, "b2revb"),
        (actual.a2a, "a2a"),
    ):
        torch.testing.assert_close(local, getattr(original, name), rtol=0, atol=0)
    assert actual.scope == tuple(map(tuple, original.a_scope.tolist()))
    # Regression for batches with no bonds, including padding column zero.
    assert padded_graph(native_batch(("[He]", "[Na+]"))).a2b.shape == (3, 1)


def test_descriptors_match_actual_normalizer_not_distribution_summary_statistics():
    distributions, names, normalize = descriptor_reference()
    assert tuple(names) == RDKIT_2D_DESCRIPTOR_NAMES
    assert all(distributions[name] == _DISTRIBUTION_PARAMETERS[name] for name in names)
    for smiles in SMILES:
        molecule = Chem.MolFromSmiles(smiles)
        expected = np.nan_to_num([normalize(name, molecule) for name in names], nan=0.0)
        np.testing.assert_allclose(
            compute_rdkit2d_normalized(molecule), expected, rtol=0, atol=0
        )


@pytest.mark.parametrize("profile", MVGNN_PROFILES, ids=lambda p: p.name)
def test_profiles_match_source_parser_and_launch_scripts(source, profile):
    script = next(
        (
            path.split("/")[-1][:-3]
            for path in profile.source_files
            if path.startswith("scripts/")
        ),
        None,
    )
    args = source_args(source, script, profile.parameters["classification"])
    parameters = profile.parameters
    assert parameters == {
        "hidden_dim": int(100 * args.hidden_size),
        "depth": args.depth,
        "dropout": args.dropout,
        "bias": args.bias,
        "attach_features": not args.no_attach_fea,
        "self_attention": args.self_attention,
        "attn_hidden": args.attn_hidden,
        "attn_out": args.attn_out,
        "ffn_hidden_dim": args.ffn_hidden_size * 100,
        "ffn_num_layers": args.ffn_num_layers,
        "descriptor_dim": args.features_dim,
        "classification": args.dataset_type == "classification",
    }
    assert profile.training["epochs"] == args.epochs
    assert profile.training["batch_size"] == args.batch_size
    assert profile.training["weight_decay"] == args.weight_decay
    assert profile.training["learning_rate"] == args.init_lr
    assert profile.training["scheduler_parameters"] == {
        "warmup_epochs": args.warmup_epochs,
        "max_lr": args.max_lr,
        "final_lr": args.final_lr,
        "steps_per_epoch": "floor",
        "initial_step": 1,
    }
    assert args.dist_coff == CrossViewObjective().metadata()["dist_coff"]
    assert args.fine_tune_coff == 1
    assert args.bond_drop_rate == 0
    assert not args.dense and not args.undirected and not args.atom_messages
    assert args.activation == "ReLU"
    if script:
        assert args.no_features_scaling


@pytest.mark.parametrize("profile", MVGNN_PROFILES, ids=lambda p: p.name)
def test_source_initialization_heads_gradients_and_adam_with_dropout(source, profile):
    script = next(
        (
            path.split("/")[-1][:-3]
            for path in profile.source_files
            if path.startswith("scripts/")
        ),
        None,
    )
    args = source_args(source, script, profile.parameters["classification"])
    torch.manual_seed(271)
    expected = reference_model(source, args)
    torch.manual_seed(271)
    actual = SourceMVGNNcross(num_targets=3, **profile.parameters)
    reference_parameters = dict(expected.named_parameters())
    assert set(dict(actual.named_parameters())) == set(reference_parameters)
    for name, value in actual.named_parameters():
        torch.testing.assert_close(value, reference_parameters[name], rtol=0, atol=0)
    smiles = SMILES[:5]
    batch = native_batch(smiles, descriptors=bool(script))
    source_graph = source["BatchMolGraph"](
        [source["MolGraph"](value, args) for value in smiles], args
    )
    features = batch.mvgnn_descriptors.numpy() if script else None
    torch.manual_seed(114)
    source_heads = expected(source_graph.get_components(), features)
    torch.manual_seed(114)
    output = actual.forward_training(batch)
    for index, reference in enumerate(source_heads):
        torch.testing.assert_close(
            output.components[f"view_{index}"], reference, rtol=0, atol=0
        )
    targets = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    mask = torch.tensor(
        [[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 1]], dtype=torch.bool
    )
    adapter = (
        BinaryClassificationTaskAdapter()
        if args.dataset_type == "classification"
        else RegressionTaskAdapter()
    )
    actual_loss = CrossViewObjective()(output, targets, mask, adapter)
    source_loss = (
        expected.get_loss_func(args)(source_heads, targets) * mask
    ).sum() / mask.sum()
    torch.testing.assert_close(actual_loss.loss, source_loss, rtol=0, atol=0)
    actual_loss.loss.backward()
    source_loss.backward()
    for name, parameter in actual.named_parameters():
        torch.testing.assert_close(
            parameter.grad, reference_parameters[name].grad, rtol=0, atol=0
        )
    optimizer = torch.optim.Adam(
        actual.parameters(), lr=args.init_lr, weight_decay=args.weight_decay
    )
    source_optimizer = source["build_optimizer"](expected, args)
    optimizer.step()
    source_optimizer.step()
    for name, parameter in actual.named_parameters():
        torch.testing.assert_close(
            parameter, reference_parameters[name], rtol=0, atol=0
        )
    expected.eval()
    actual.eval()
    with torch.no_grad():
        source_prediction = expected(source_graph.get_components(), features)
        prediction = actual(batch)
        if args.dataset_type == "classification":
            prediction = prediction.sigmoid()
        torch.testing.assert_close(prediction, source_prediction, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("bias", [False, True])
def test_source_padding_depends_on_companion_only_with_encoder_bias(source, bias):
    args = source_args(source, None)
    args.bias = bias
    torch.manual_seed(43)
    expected = reference_model(source, args)
    spec = select_method_profile(
        get_model_spec("mvgnn_cross"), "cd_mvgnn_b48f4cd_cli_regression"
    )
    parameters = {**spec.selected_profile.parameters, "bias": bias}
    actual = SourceMVGNNcross(num_targets=3, **parameters)
    if bias:
        with torch.no_grad():
            expected.encoders.encoder.W_nin.bias.fill_(0.125)
    actual.load_state_dict(dict(expected.named_parameters()))
    expected.eval()
    actual.eval()
    values = []
    with torch.no_grad():
        for companion in ("CCCC", "CC(C)(C)O"):
            smiles = ("CCO", companion)
            graph = source["BatchMolGraph"](
                [source["MolGraph"](value, args) for value in smiles], args
            )
            wanted = expected(graph.get_components(), None)
            found = actual(native_batch(smiles))
            torch.testing.assert_close(found, wanted)
            values.append(wanted[0])
    assert (not torch.allclose(*values)) is bias
    assert runtime_spec(spec, parameters).batch_dependent is bias


def test_source_schedule_matches_first_step_floor_count_and_tail(source, tmp_path):
    dataset = MOLECULENET_DATASETS[0]
    config = build_smoke_config(
        dataset,
        fixture_path=tmp_path / "x.csv",
        output_dir=tmp_path,
        model_names=["mvgnn_cross"],
        epochs=1,
        device="cpu",
        seed=19,
    )
    profile = MVGNN_PROFILES[0]
    training = replace(config.training, **profile.training)
    args = source_args(source, "bace")
    args.train_data_size = 103
    expected = reference_model(source, args)
    source_optimizer = source["build_optimizer"](expected, args)
    scheduler = source["build_lr_scheduler"](source_optimizer, args)
    optimizer = build_optimizer(nn.Linear(1, 1), training)
    actual = build_scheduler(optimizer, training, 4, num_training_samples=103)
    for _ in range(405):
        assert optimizer.param_groups[0]["lr"] == pytest.approx(
            scheduler.get_lr()[0], rel=1e-12
        )
        assert scheduler.get_lr()[0] == scheduler.get_lr()[1]
        optimizer.step()
        source_optimizer.step()
        actual.step()
        scheduler.step()
    with pytest.raises(ValueError, match="reduce batch_size explicitly"):
        build_scheduler(optimizer, training, 1, num_training_samples=5)


def test_profile_factory_is_used_by_registry():
    spec = select_method_profile(get_model_spec("mvgnn_cross"), MVGNN_PROFILES[0].name)
    model = build_model(spec, {}, BuildContext(153, 14, 1))
    assert isinstance(model, SourceMVGNNcross)
    assert model.encoders.encoder.W_nin.out_features == 500


def test_probability_ensemble_and_masked_disagreement():
    from molgnn.models.base import ModelTrainingOutput

    model = SourceMVGNNcross(num_targets=2, classification=True)
    first = torch.tensor([[8.0, -8.0], [1.0, 1.0]], requires_grad=True)
    second = torch.tensor([[-2.0, 2.0], [3.0, -3.0]], requires_grad=True)
    predictions = model._prediction((first, second))
    torch.testing.assert_close(
        predictions.sigmoid(), (first.sigmoid() + second.sigmoid()) / 2
    )
    assert not torch.allclose(predictions.sigmoid(), ((first + second) / 2).sigmoid())
    mask = torch.tensor([[True, True], [False, False]])
    targets = torch.tensor([[1.0, 0.0], [float("nan"), float("nan")]])
    output = ModelTrainingOutput(
        predictions, components={"view_0": first, "view_1": second}
    )
    objective = CrossViewObjective()
    result = objective(output, targets, mask, BinaryClassificationTaskAdapter())
    assert result.terms["disagreement"].loss.item() == pytest.approx(10.0)
    result.loss.backward()
    assert (
        torch.count_nonzero(first.grad[1:]) == torch.count_nonzero(second.grad[1:]) == 0
    )
    assert (
        objective(
            output, targets, torch.zeros_like(mask), BinaryClassificationTaskAdapter()
        )
        is None
    )


@pytest.mark.parametrize("dataset", MOLECULENET_DATASETS, ids=lambda spec: spec.name)
def test_native_profiles_train_on_all_moleculenet_schemas(tmp_path, dataset):
    path = write_moleculenet_fixture(dataset, tmp_path / "data.csv")
    config = build_smoke_config(
        dataset,
        fixture_path=path,
        output_dir=tmp_path,
        model_names=["mvgnn_cross"],
        epochs=1,
        device="cpu",
        seed=19,
    )
    known_scripts = {
        profile.name.removeprefix("cd_mvgnn_b48f4cd_") for profile in MVGNN_PROFILES
    }
    suffix = (
        dataset.name if dataset.name in known_scripts else "cli_binary_classification"
    )
    profile = next(
        profile
        for profile in MVGNN_PROFILES
        if profile.name == f"cd_mvgnn_b48f4cd_{suffix}"
    )
    scheduler = {**profile.training["scheduler_parameters"], "warmup_epochs": 0}
    config = replace(
        config,
        model_overrides={
            "mvgnn_cross": ModelOverrideConfig(
                parameters={},
                profile=profile.name,
                training={
                    "epochs": 1,
                    "batch_size": 3,
                    "scheduler_parameters": scheduler,
                },
            )
        },
    )
    result = run_benchmark(config)
    assert not result.failed
    assert len(result.completed) == 1
    run_path = result.completed[0]
    manifest = json.loads((run_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["method"]["profile_id"] == profile.name
    assert (
        manifest["method"]["parameters"]["hidden_dim"]
        == profile.parameters["hidden_dim"]
    )
    assert manifest["method"]["objective"]["dist_coff"] == 0.1
    assert manifest["method"]["source_deviations"]["training.epochs"]["effective"] == 1
    assert (run_path / "best.ckpt").exists()


@pytest.mark.parametrize("dataset_name", ("esol", "bace"))
def test_source_profile_survives_cli_tune_lock_evaluate(tmp_path, dataset_name):
    import csv

    import yaml

    dataset = next(spec for spec in MOLECULENET_DATASETS if spec.name == dataset_name)
    fixture = write_moleculenet_fixture(dataset, tmp_path / "data.csv")
    profile = next(
        profile
        for profile in MVGNN_PROFILES
        if profile.name == f"cd_mvgnn_b48f4cd_{dataset_name}"
    )
    raw = {
        "experiment": {
            "name": "native_cross",
            "output_dir": str(tmp_path),
            "seeds": [3, 7],
        },
        "data": {
            "path": str(fixture),
            "split": "predefined",
            "split_column": "split",
            "target_columns": list(dataset.target_columns),
        },
        "model": {"name": "mvgnn_cross", "profile": profile.name},
        "training": {
            "epochs": 2,
            "batch_size": 3,
            "device": "cpu",
            "scheduler_parameters": {
                **profile.training["scheduler_parameters"],
                "warmup_epochs": 1,
            },
        },
        "task": {
            "type": "binary_classification" if dataset_name == "bace" else "regression",
            "loss": "bce_with_logits" if dataset_name == "bace" else "mse",
            "metrics": ["roc_auc", "average_precision"]
            if dataset_name == "bace"
            else ["rmse", "mae"],
            "target_scaling": dataset_name == "esol",
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["tune", "--config", str(path)]) == 0
    root = tmp_path / "native_cross"
    assert not list(root.rglob("test_predictions.csv"))
    assert main(["lock-selection", "--run-root", str(root)]) == 0
    assert (
        main(["evaluate-locked", "--selection", str(root / "selection.lock.json")]) == 0
    )
    summary = json.loads(
        (root / "evaluation/evaluation.json").read_text(encoding="utf-8")
    )
    assert summary["completed_run_count"] == 2 and summary["failed_run_count"] == 0
    for prediction in (root / "evaluation").glob("*/seed_*/test_predictions.csv"):
        with prediction.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 2
        if dataset_name == "bace":
            assert all(0 <= float(row["prediction"]) <= 1 for row in rows)
