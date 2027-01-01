"""Actual-source graph, encoder, gradient, checkpoint and recipe comparisons."""

import argparse

import numpy as np
import pytest
import torch
from grover_oracle import CHECKPOINT, source_args, source_graph, source_namespace
from torch_geometric.data import Batch

from molgnn.config import TrainingConfig
from molgnn.featurizer import featurize_smiles
from molgnn.models.grover_2021.features import add_grover_features, padded_graph
from molgnn.models.grover_2021.native import SourceGROVER
from molgnn.models.grover_2021.profiles import GROVER_OBJECTIVE, grover_profiles
from molgnn.recipes import build_optimizer, build_scheduler
from molgnn.tasks import BinaryClassificationTaskAdapter, RegressionTaskAdapter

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
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def source():
    return source_namespace()


def native_batch(smiles=SMILES, *, descriptors=False):
    return Batch.from_data_list(
        [
            add_grover_features(
                featurize_smiles(
                    value, targets=[0.0, 1.0], target_mask=[True, True], sample_id=index
                ),
                descriptors=descriptors,
            )
            for index, value in enumerate(smiles)
        ]
    )


def parameters(args):
    names = (
        "hidden_size",
        "depth",
        "num_attn_head",
        "num_mt_block",
        "dropout",
        "activation",
        "bias",
        "dense",
        "undirected",
        "ffn_hidden_size",
        "ffn_num_layers",
        "self_attention",
        "attn_hidden",
        "attn_out",
    )
    return {
        **{name: getattr(args, name) for name in names},
        "classification": args.dataset_type == "classification",
        "num_targets": args.output_size,
        "descriptor_dim": args.features_dim,
        "initialization": "scratch",
    }


def test_features_padding_and_all_index_domains_match_source(source):
    for smiles in (SMILES, ("[He]", "[Na+]"), ("CC.CC", "C1CCC1")):
        expected = source_graph(source, smiles)
        actual = padded_graph(native_batch(smiles))
        for found, wanted in zip(
            (actual.atoms, actual.bonds, actual.a2b, actual.b2a, actual.b2revb),
            expected[:5],
            strict=True,
        ):
            torch.testing.assert_close(found, wanted, rtol=0, atol=0)
        assert actual.scope == tuple(map(tuple, expected[5].tolist()))
        torch.testing.assert_close(actual.a2a, expected[7], rtol=0, atol=0)


def test_numpy2_scalar_conversion_preserves_source_depth_draw():
    source = source_namespace(scalar_numpy_compat=False)
    expected = source["build_model"](source_args())
    graph = source_graph(source, ("CCO",))
    if np.lib.NumpyVersion(np.__version__) >= "2.4.0":
        with pytest.raises(TypeError, match="0-dimensional arrays"):
            expected(graph, [None])
    else:
        assert len(expected(graph, [None])) == 2


@pytest.mark.parametrize("classification", (True, False))
@pytest.mark.parametrize("attention", (True, False))
@pytest.mark.parametrize("dropout", (0.0, 0.2))
def test_source_initialization_training_heads_gradients_and_adam(
    source, classification, attention, dropout
):
    args = source_args(
        dataset_type="classification" if classification else "regression",
        self_attention=attention,
        dropout=dropout,
        ffn_num_layers=3,
        num_mt_block=2,
    )
    torch.manual_seed(23)
    expected = source["build_model"](args)
    torch.manual_seed(23)
    actual = SourceGROVER(**parameters(args))
    assert set(actual.state_dict()) == set(expected.state_dict())
    for name, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[name], value, rtol=0, atol=0)
    # The author initializer zeroes LayerNorm/PReLU weights. A nonzero test
    # fixture makes the subsequent message, attention and gradient check meaningful.
    with torch.no_grad():
        for name, parameter in expected.named_parameters():
            if parameter.ndim == 1 and name.endswith("weight"):
                parameter.fill_(0.25 if "act_func" in name or "ffn" in name else 1.0)
    actual.load_state_dict(expected.state_dict())
    graph = source_graph(source, SMILES)
    batch = native_batch()
    targets = torch.tensor(
        [[float(index % 2), float((index + 1) % 2)] for index in range(len(SMILES))]
    )
    mask = torch.ones_like(targets, dtype=torch.bool)
    mask[1, 0] = False
    adapter = (
        BinaryClassificationTaskAdapter() if classification else RegressionTaskAdapter()
    )
    objective = GROVER_OBJECTIVE.fit({"first": {}, "second": {}})
    expected_optimizer = source["build_optimizer"](expected, args)
    actual_optimizer = torch.optim.Adam(
        actual.parameters(), lr=args.init_lr, weight_decay=args.weight_decay
    )
    assert len(expected_optimizer.param_groups[1]["params"]) == 0
    for step in range(2):
        np.random.seed(71 + step)
        torch.manual_seed(71 + step)
        wanted = expected(graph, [None] * len(SMILES))
        expected_loss = (
            source["GroverFinetuneTask"].get_loss_func(args)(wanted, targets) * mask
        ).sum() / mask.sum()
        expected_loss.backward()
        expected_rng = np.random.get_state()
        np.random.seed(71 + step)
        torch.manual_seed(71 + step)
        found = actual.forward_training(batch)
        for index, value in enumerate(wanted):
            torch.testing.assert_close(
                found.components[f"view_{index}"], value, rtol=1e-6, atol=1e-7
            )
        actual_loss = objective(found, targets, mask, adapter).loss
        torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-6, atol=1e-7)
        actual_loss.backward()
        np.testing.assert_array_equal(np.random.get_state()[1], expected_rng[1])
        assert np.random.get_state()[2] == expected_rng[2]
        for (name, wanted_parameter), (actual_name, found_parameter) in zip(
            expected.named_parameters(), actual.named_parameters(), strict=True
        ):
            assert name == actual_name
            if wanted_parameter.grad is None:
                assert found_parameter.grad is None
            else:
                torch.testing.assert_close(
                    found_parameter.grad, wanted_parameter.grad, rtol=2e-5, atol=2e-6
                )
        expected_optimizer.step()
        actual_optimizer.step()
        expected_optimizer.zero_grad()
        actual_optimizer.zero_grad()
        for name, value in expected.state_dict().items():
            torch.testing.assert_close(
                actual.state_dict()[name], value, rtol=2e-5, atol=2e-6
            )
    expected.eval()
    actual.eval()
    wanted = expected(graph, [None] * len(SMILES))
    found = actual(batch)
    torch.testing.assert_close(
        found.sigmoid() if classification else found, wanted, rtol=1e-5, atol=1e-6
    )


def test_published_base_checkpoint_all_four_streams_match_author(source):
    args = source_args(
        hidden_size=800, ffn_hidden_size=200, output_size=1, num_tasks=1, attn_out=128
    )
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    torch.manual_seed(11)
    expected = source["build_model"](args)
    expected.load_state_dict({**expected.state_dict(), **checkpoint["state_dict"]})
    torch.manual_seed(11)
    actual = SourceGROVER(
        **{
            **parameters(args),
            "initialization": "pretrained",
            "pretrained_checkpoint": str(CHECKPOINT),
        }
    )
    expected.eval()
    actual.eval()
    smiles = ("CCO", "C(C)(N)O", "[He]")
    graph = source_graph(source, smiles)
    batch = native_batch(smiles)
    with torch.no_grad():
        wanted = expected.grover(graph)
        found = actual.grover(padded_graph(batch))
        for name, value in wanted.items():
            torch.testing.assert_close(found[name], value, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            actual(batch).sigmoid(),
            expected(graph, [None] * len(smiles)),
            rtol=1e-5,
            atol=1e-6,
        )
    assert actual.initialization_report["encoder_tensors"] == len(
        checkpoint["state_dict"]
    )
    assert float(found["atom_from_atom"].std()) > 0.01

    # The author graph uses the batch's maximum degree as the padding width.
    probabilities = []
    with torch.no_grad():
        for companion in ("CCCC", "CC(C)(C)O"):
            pair = ("CCO", companion)
            wanted = expected(source_graph(source, pair), [None, None])
            found = actual(native_batch(pair)).sigmoid()
            torch.testing.assert_close(found, wanted, rtol=1e-5, atol=1e-6)
            probabilities.append(float(wanted[0, 0]))
    assert abs(probabilities[0] - probabilities[1]) > 1e-4
    assert all(profile.batch_dependent for profile in grover_profiles())


def test_profile_recipe_and_noam_match_source_parser_checkpoint_and_readme(source):
    parser = argparse.ArgumentParser()
    source["add_finetune_args"](parser)
    args = parser.parse_args(
        [
            "--data_path",
            "unused.csv",
            "--dataset_type",
            "classification",
            "--ffn_hidden_size",
            "200",
            "--batch_size",
            "32",
            "--epochs",
            "10",
            "--init_lr",
            "0.00015",
            "--no_features_scaling",
        ]
    )
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    for name, value in vars(checkpoint["args"]).items():
        if name in source["get_model_args"]():
            setattr(args, name, value)
    profile = grover_profiles()[0]
    for name, value in profile.parameters.items():
        if hasattr(args, name):
            assert value == getattr(args, name)
    for field, source_name in (
        ("learning_rate", "init_lr"),
        ("weight_decay", "weight_decay"),
        ("epochs", "epochs"),
        ("batch_size", "batch_size"),
        ("patience", "early_stop_epoch"),
    ):
        assert profile.training[field] == getattr(args, source_name)
    model = torch.nn.Linear(2, 2)
    training = TrainingConfig(
        **profile.training,
        monitor="val_loss",
        monitor_mode="min",
        device="cpu",
        num_workers=0,
    )
    actual_optimizer = build_optimizer(model, training)
    expected_optimizer = torch.optim.Adam(model.parameters(), lr=args.init_lr)
    args.train_data_size = 100
    expected = source["build_lr_scheduler"](expected_optimizer, args)
    actual = build_scheduler(actual_optimizer, training, 4, num_training_samples=100)
    for _ in range(35):
        assert actual_optimizer.param_groups[0]["lr"] == pytest.approx(
            expected_optimizer.param_groups[0]["lr"]
        )
        expected_optimizer.step()
        actual_optimizer.step()
        expected.step()
        actual.step()


def test_checkpoint_does_not_allow_semantic_or_digest_mismatch(tmp_path):
    with pytest.raises(ValueError, match="configuration mismatch: depth"):
        SourceGROVER(num_targets=1, depth=5, pretrained_checkpoint=str(CHECKPOINT))
    invalid = tmp_path / "invalid.pt"
    invalid.write_bytes(b"invalid checkpoint")
    with pytest.raises(ValueError, match="pinned official"):
        SourceGROVER(num_targets=1, hidden_size=16, pretrained_checkpoint=str(invalid))
