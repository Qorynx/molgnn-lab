"""MolCLR source graph, core, gradients, optimizer, views and checkpoint fidelity."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest
import torch
import yaml
from molclr_oracle import source_dataset, source_model, source_namespace, source_path
from torch.nn import functional as F
from torch_geometric.data import Batch

from molgnn.featurizer import featurize_smiles
from molgnn.methods import select_method_profile
from molgnn.models import register_builtin_models
from molgnn.models.molclr_2022.augmentation import molclr_views
from molgnn.models.molclr_2022.features import (
    add_molclr_features,
    native_graph_batch,
    source_graph,
)
from molgnn.models.molclr_2022.native import SourceMolCLRFinetune
from molgnn.models.molclr_2022.objective import MolCLRClassificationObjective
from molgnn.models.molclr_2022.pretraining import (
    MolCLRPretrainer,
    contrastive_loss,
    nt_xent,
    pretraining_optimizer,
)
from molgnn.models.molclr_2022.profiles import molclr_profiles
from molgnn.moleculenet_smoke import MOLECULENET_DATASETS, build_smoke_config
from molgnn.recipes import build_optimizer
from molgnn.registry import BuildContext, build_model, get_model_spec
from molgnn.tasks import BinaryClassificationTaskAdapter, RegressionTaskAdapter
from molgnn.transforms import register_builtin_transforms

SMILES = ("CCO", "c1ccccc1", "C[C@H](O)F", "F/C=C/F", "[NH4+]", "CC(=O)[O-]")


@pytest.fixture(scope="module", autouse=True)
def runtime():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    register_builtin_models()
    register_builtin_transforms()
    yield
    torch.set_num_threads(previous)


def native_batch(smiles=SMILES):
    return Batch.from_data_list(
        [
            add_molclr_features(
                featurize_smiles(
                    value, targets=[0.0], target_mask=[True], sample_id=index
                )
            )
            for index, value in enumerate(smiles)
        ]
    )


def training_config(tmp_path, profile):
    config = build_smoke_config(
        MOLECULENET_DATASETS[0],
        fixture_path=tmp_path / "data.csv",
        output_dir=tmp_path,
        model_names=[f"molclr_{profile.parameters['variant']}"],
        epochs=1,
        device="cpu",
        seed=19,
    )
    return replace(config.training, **profile.training)


def test_native_features_and_offsets_match_source_with_explicit_hydrogens():
    dataset = source_dataset(SMILES)
    expected = Batch.from_data_list(
        [dataset.__getitem__(index) for index in range(len(SMILES))]
    )
    batch = native_batch()
    for actual, field in zip(
        native_graph_batch(batch),
        ("x", "edge_index", "edge_attr", "batch"),
        strict=True,
    ):
        torch.testing.assert_close(actual, getattr(expected, field), rtol=0, atol=0)
    assert batch.molclr_x.shape[0] > batch.x.shape[0]
    isolated = native_batch(("[He]", "[Na+]"))
    assert isolated.molclr_edge_attr.shape == (0, 2)
    assert source_graph("CCO", explicit_hydrogens=False).num_nodes == 3


@pytest.mark.parametrize("variant", ("gin", "gcn"))
def test_presets_match_original_yaml_and_constructor(variant):
    config = yaml.safe_load(source_path("config_finetune.yaml").read_text())
    for profile in molclr_profiles(variant):
        for name, value in config["model"].items():
            assert profile.parameters[name] == value
        assert profile.training["batch_size"] == config["batch_size"]
        assert profile.training["epochs"] == config["epochs"]
        assert profile.training["learning_rate"] == config["init_base_lr"]
        assert profile.training["learning_rate_overrides"] == {
            "pred_head.": config["init_lr"]
        }
        assert profile.training["weight_decay"] == float(config["weight_decay"])
        assert profile.parameters["pred_n_layer"] == (2 if variant == "gin" else 1)


@pytest.mark.parametrize("variant", ("gin", "gcn"))
@pytest.mark.parametrize("loss_name", ("ce", "mse", "mae"))
def test_source_predictions_gradients_and_adam_updates(variant, loss_name, tmp_path):
    classification = loss_name == "ce"
    torch.manual_seed(37)
    expected = source_model(
        variant,
        task="classification" if classification else "regression",
        feat_dim=512,
        drop_ratio=0.3,
    )
    torch.manual_seed(37)
    actual = SourceMolCLRFinetune(
        1, variant=variant, classification=classification, initialization="scratch"
    )
    assert set(actual.state_dict()) == set(expected.state_dict())
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
    dataset = source_dataset(SMILES)
    original_batch = Batch.from_data_list(
        [dataset.__getitem__(i) for i in range(len(SMILES))]
    )
    batch = native_batch()
    targets = torch.tensor([[0.0], [1.0], [1.0], [0.0], [1.0], [0.0]])
    mask = torch.ones_like(targets, dtype=torch.bool)
    source_optimizer = torch.optim.Adam(
        [
            {
                "params": [
                    p for n, p in expected.named_parameters() if "pred_head" not in n
                ],
                "lr": 1e-4,
            },
            {"params": [p for n, p in expected.named_parameters() if "pred_head" in n]},
        ],
        lr=5e-4,
        weight_decay=1e-6,
    )
    profile = next(
        profile
        for profile in molclr_profiles(variant)
        if profile.name.endswith(f"_{loss_name}")
    )
    optimizer = build_optimizer(actual, training_config(tmp_path, profile))
    for step in range(2):
        torch.manual_seed(41 + step)
        _, source_logits = expected(original_batch)
        torch.manual_seed(41 + step)
        output = actual.forward_training(batch)
        if classification:
            torch.testing.assert_close(
                output.components["class_logits"][:, 0], source_logits
            )
            loss = MolCLRClassificationObjective()(
                output, targets, mask, BinaryClassificationTaskAdapter()
            ).loss
            source_loss = F.cross_entropy(source_logits, targets[:, 0].long())
        else:
            loss = RegressionTaskAdapter(loss_name=loss_name).loss(
                output.prediction, targets, mask
            )
            source_loss = (F.mse_loss if loss_name == "mse" else F.l1_loss)(
                source_logits, targets
            )
        torch.testing.assert_close(loss, source_loss, rtol=1e-6, atol=1e-6)
        loss.backward()
        source_loss.backward()
        for (name, parameter), (expected_name, expected_parameter) in zip(
            actual.named_parameters(), expected.named_parameters(), strict=True
        ):
            assert name == expected_name
            torch.testing.assert_close(
                parameter.grad, expected_parameter.grad, rtol=1e-5, atol=1e-6
            )
        optimizer.step()
        source_optimizer.step()
        for name, value in expected.state_dict().items():
            torch.testing.assert_close(
                actual.state_dict()[name], value, rtol=1e-5, atol=1e-6
            )
        optimizer.zero_grad()
        source_optimizer.zero_grad()
    actual.eval()
    expected.eval()
    _, logits = expected(original_batch)
    if classification:
        torch.testing.assert_close(actual(batch).sigmoid(), logits.softmax(-1)[:, 1:2])
    else:
        torch.testing.assert_close(actual(batch), logits)


@pytest.mark.parametrize("variant", ("gin", "gcn"))
def test_official_pretrained_transfer_is_strict_and_matches_source(variant, tmp_path):
    checkpoint = source_path(f"ckpt/pretrained_{variant}/checkpoints/model.pth")
    spec = select_method_profile(
        get_model_spec(f"molclr_{variant}"), molclr_profiles(variant)[0].name
    )
    torch.manual_seed(19)
    actual = build_model(
        spec, {"pretrained_checkpoint": str(checkpoint)}, BuildContext(153, 14, 1)
    ).eval()
    torch.manual_seed(19)
    expected = source_model(variant, feat_dim=512, drop_ratio=0.3).eval()
    expected.load_my_state_dict(
        torch.load(checkpoint, weights_only=True, map_location="cpu")
    )
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
    assert actual.pretrained_provenance["encoder_tensors"] > 40
    with pytest.raises(ValueError, match="one target"):
        build_model(
            spec, {"pretrained_checkpoint": str(checkpoint)}, BuildContext(153, 14, 2)
        )
    with pytest.raises(ValueError, match="requires pretrained_checkpoint"):
        build_model(spec, {}, BuildContext(153, 14, 1))
    bad = tmp_path / "corrupt.pth"
    bad.write_bytes(checkpoint.read_bytes() + b"modified")
    with pytest.raises(ValueError, match="pinned official artifact"):
        build_model(spec, {"pretrained_checkpoint": str(bad)}, BuildContext(153, 14, 1))


@pytest.mark.parametrize("augmentation", ("node", "subgraph", "mix"))
@pytest.mark.parametrize("seed", (1, 17, 41))
def test_views_match_original_rng_draws_and_graphs(augmentation, seed):
    dataset = source_dataset(SMILES[:4], augmentation=augmentation)
    for index, smiles in enumerate(SMILES[:4]):
        random.seed(seed)
        expected = dataset.__getitem__(index)
        actual = molclr_views(
            smiles, rng=random.Random(seed), augmentation=augmentation
        )
        for observed, reference in zip(actual, expected, strict=True):
            for field in ("x", "edge_index", "edge_attr"):
                value = getattr(reference, field)
                if field == "edge_attr":
                    value = value.reshape(-1, 2)
                torch.testing.assert_close(
                    getattr(observed, field), value, rtol=0, atol=0
                )


@pytest.mark.parametrize("cosine", (False, True))
def test_nt_xent_matches_source_loss_and_gradients(cosine):
    source_loss = source_namespace("utils/nt_xent.py")["NTXentLoss"](
        "cpu", 4, 0.1, cosine
    )
    torch.manual_seed(73)
    first = torch.randn(4, 8, requires_grad=True)
    second = torch.randn(4, 8, requires_grad=True)
    expected = source_loss(first, second)
    actual = nt_xent(first, second, use_cosine_similarity=cosine)
    torch.testing.assert_close(actual, expected)
    for observed, reference in zip(
        torch.autograd.grad(actual, (first, second)),
        torch.autograd.grad(expected, (first, second)),
        strict=True,
    ):
        torch.testing.assert_close(observed, reference)


@pytest.mark.parametrize("variant", ("gin", "gcn"))
def test_pretraining_encoder_and_contrastive_optimizer_step(variant):
    config = yaml.safe_load(source_path("config.yaml").read_text())
    torch.manual_seed(51)
    actual = MolCLRPretrainer(variant=variant, **config["model"])
    torch.manual_seed(51)
    expected = source_model(variant, pretrain=True, **config["model"])
    views = [molclr_views(smiles, rng=random.Random(17)) for smiles in SMILES[:4]]
    first = Batch.from_data_list([pair[0] for pair in views])
    second = Batch.from_data_list([pair[1] for pair in views])
    source_loss = source_namespace("utils/nt_xent.py")["NTXentLoss"](
        "cpu", 4, **config["loss"]
    )
    actual_loss = contrastive_loss(actual, first, second)
    expected_loss = source_loss(
        F.normalize(expected(first)[1], dim=1), F.normalize(expected(second)[1], dim=1)
    )
    torch.testing.assert_close(actual_loss, expected_loss)
    actual_loss.backward()
    expected_loss.backward()
    optimizer, schedule = pretraining_optimizer(actual)
    expected_optimizer = torch.optim.Adam(
        expected.parameters(),
        lr=config["init_lr"],
        weight_decay=float(config["weight_decay"]),
    )
    for (name, parameter), (expected_name, expected_parameter) in zip(
        actual.named_parameters(), expected.named_parameters(), strict=True
    ):
        assert name == expected_name
        torch.testing.assert_close(parameter.grad, expected_parameter.grad)
    optimizer.step()
    expected_optimizer.step()
    for name, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[name], value)
    assert schedule.T_max == config["epochs"] - config["warm_up"]


def test_source_failure_branches_are_not_silently_corrected():
    broken_head = source_model("gin", pred_act="relu")
    with pytest.raises(RuntimeError, match="mat1 and mat2"):
        broken_head(Batch.from_data_list([source_graph("CCO"), source_graph("CCN")]))
    with pytest.raises(ValueError, match="ReLU head"):
        SourceMolCLRFinetune(
            1,
            variant="gin",
            classification=True,
            pred_act="relu",
            initialization="scratch",
        )
    namespace = source_namespace("finetune.py")
    finetune = object.__new__(namespace["FineTune"])
    batch = Batch.from_data_list([source_graph("CCO"), source_graph("CCN")])
    from types import SimpleNamespace

    finetune.dataset = SimpleNamespace(get_data_loaders=lambda: ([batch], [], []))
    for task in ("qm7", "qm9"):
        finetune.config = {"task_name": task}
        with pytest.raises(ValueError, match="too many values to unpack"):
            finetune.train()
    with pytest.raises(ValueError, match="cannot terminate"):
        import networkx as nx

        from molgnn.models.molclr_2022.augmentation import _remove_subgraph

        _remove_subgraph(
            nx.Graph([(0, 1), *[(i, i + 1) for i in range(2, 14)]]),
            0,
            0.25,
            stop_at_component=False,
        )


def test_parameter_group_overrides_reject_missing_or_overlapping_prefixes(tmp_path):
    model = SourceMolCLRFinetune(
        1, variant="gin", classification=True, initialization="scratch"
    )
    training = training_config(tmp_path, molclr_profiles("gin")[0])
    with pytest.raises(ValueError, match="matches no parameters"):
        build_optimizer(
            model, replace(training, learning_rate_overrides={"absent.": 1e-4})
        )
    with pytest.raises(ValueError, match="Overlapping"):
        build_optimizer(
            model,
            replace(
                training,
                learning_rate_overrides={"pred_head.": 1e-4, "pred_head.0.": 1e-3},
            ),
        )
    assert (
        len(
            build_optimizer(
                model, replace(training, learning_rate_overrides={})
            ).param_groups
        )
        == 1
    )
