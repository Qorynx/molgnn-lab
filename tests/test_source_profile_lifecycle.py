"""Native profile persistence through actual training, locks and inference."""

from __future__ import annotations

import csv
import json
from dataclasses import replace

import pytest
import torch
import yaml
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from molgnn.checkpointing import load_checkpoint
from molgnn.cli import main
from molgnn.config import ModelOverrideConfig, load_config
from molgnn.dataset import TrainingLoaders
from molgnn.locked_evaluation import evaluate_locked
from molgnn.models.attentivefp_profiles import ATTENTIVEFP_CLASSIFICATION_PROFILES
from molgnn.moleculenet_smoke import (
    MOLECULENET_DATASETS,
    build_smoke_config,
    write_moleculenet_fixture,
)
from molgnn.runner import run_benchmark
from molgnn.selection import lock_selection
from molgnn.tasks import RegressionTaskAdapter
from molgnn.trainer import fit


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("dataset", [spec.name for spec in MOLECULENET_DATASETS])
def test_dmpnn_native_profile_all_moleculenet_schemas(tmp_path, dataset):
    spec = next(spec for spec in MOLECULENET_DATASETS if spec.name == dataset)
    path = write_moleculenet_fixture(spec, tmp_path / "data.csv")
    config = build_smoke_config(
        spec,
        fixture_path=path,
        output_dir=tmp_path,
        model_names=["dmpnn"],
        epochs=1,
        device="cpu",
        seed=19,
    )
    # Only the training duration/batch size are shortened; source widths remain 300.
    config = replace(
        config,
        model_overrides={
            "dmpnn": ModelOverrideConfig(
                parameters={},
                training={
                    "epochs": 1,
                    "batch_size": 5,
                    "scheduler_parameters": {
                        "warmup_epochs": 0,
                        "max_lr": 1e-3,
                        "final_lr": 1e-4,
                    },
                },
                profile="chemprop_2_2_3_v2",
            )
        },
    )
    result = run_benchmark(config)
    assert not result.failed
    assert len(result.completed) == 1
    manifest = json.loads(
        (result.completed[0] / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["method"]["profile_id"] == "chemprop_2_2_3_v2"
    assert manifest["method"]["parameters"]["hidden_dim"] == 300
    assert manifest["method"]["recipe"]["optimizer"] == "torch.optim.Adam"
    assert manifest["method"]["source_deviations"]["training.epochs"]["effective"] == 1
    checkpoint = load_checkpoint(result.completed[0] / "last.ckpt")
    assert checkpoint["scheduler_state_dict"]["last_epoch"] == 1
    assert checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(
        1e-4
    )


@pytest.mark.parametrize("dataset", ["esol", "freesolv", "lipo"])
def test_attentivefp_native_regression_profiles(tmp_path, dataset):
    spec = next(spec for spec in MOLECULENET_DATASETS if spec.name == dataset)
    path = write_moleculenet_fixture(spec, tmp_path / "data.csv")
    config = build_smoke_config(
        spec,
        fixture_path=path,
        output_dir=tmp_path,
        model_names=["attentivefp"],
        epochs=1,
        device="cpu",
        seed=19,
    )
    config = replace(
        config,
        task=replace(config.task, target_scaling=False),
        model_overrides={
            "attentivefp": ModelOverrideConfig(
                parameters={},
                training={"epochs": 1},
                profile=f"attentivefp_legacy_{dataset}",
            )
        },
    )
    result = run_benchmark(config)
    assert not result.failed
    manifest = json.loads(
        (result.completed[0] / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["method"]["parameters"]["hidden_dim"] == 200
    assert manifest["method"]["parameters"]["num_molecule_layers"] == (
        4 if dataset == "lipo" else 2
    )
    assert manifest["method"]["recipe"]["training"]["learning_rate"] == 10**-2.5


@pytest.mark.parametrize(
    ("dataset", "profile"),
    [
        (profile.name.removeprefix("attentivefp_legacy_"), profile.name)
        for profile in ATTENTIVEFP_CLASSIFICATION_PROFILES
    ]
    # PCBA has no source notebook: this verifies target-width compatibility
    # with an explicitly transferred Tox21 preset, not a PCBA source recipe.
    + [("pcba", "attentivefp_legacy_tox21")],
)
def test_attentivefp_classification_schema_training(tmp_path, dataset, profile):
    spec = next(spec for spec in MOLECULENET_DATASETS if spec.name == dataset)
    path = write_moleculenet_fixture(spec, tmp_path / "data.csv")
    config = build_smoke_config(
        spec,
        fixture_path=path,
        output_dir=tmp_path,
        model_names=["attentivefp"],
        epochs=1,
        device="cpu",
        seed=19,
    )
    config = replace(
        config,
        model_overrides={
            "attentivefp": ModelOverrideConfig(
                parameters={}, training={"epochs": 1}, profile=profile
            )
        },
    )
    result = run_benchmark(config)
    assert not result.failed and len(result.completed) == 1
    run = result.completed[0]
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    method = manifest["method"]
    objective = method["objective"]
    assert method["profile_id"] == profile
    assert method["objective_id"] == "attentivefp_weighted_task_ce_train_v1"
    assert objective["fit_scope"] == "train"
    assert "fit_class_weights_on_train_only" in objective["protocol_adaptations"]
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "train"]
    counts = [
        [sum(row[name] == str(label) for row in rows) for label in (0, 1)]
        for name in spec.target_columns
    ]
    assert objective["class_counts"] == counts
    checkpoint = load_checkpoint(run / "best.ckpt")
    assert (
        checkpoint["model_state_dict"]["predictor.weight"].shape[0]
        == 2 * spec.num_targets
    )
    assert checkpoint["resolved_config"]["training_objective"] == objective
    history = json.loads((run / "run_results.json").read_text(encoding="utf-8"))[
        "training"
    ]["epochs"]
    terms = history[0]["objective_terms"]
    assert len(terms) == spec.num_targets
    total = sum(term["numerator"] / term["denominator"] for term in terms.values())
    assert history[0]["loss"]["train_optimization_loss"] == pytest.approx(total)
    assert method["source_deviations"]["training.epochs"]["effective"] == 1
    if dataset == "pcba":
        assert "Tox21" in method["source"]


def test_attentivefp_classification_survives_locked_evaluation(tmp_path):
    spec = next(spec for spec in MOLECULENET_DATASETS if spec.name == "bace")
    path = write_moleculenet_fixture(spec, tmp_path / "data.csv")
    raw = {
        "experiment": {
            "name": "classification",
            "output_dir": str(tmp_path),
            "seeds": [3, 7],
        },
        "data": {
            "path": str(path),
            "split": "predefined",
            "split_column": "split",
            "target_columns": list(spec.target_columns),
        },
        "model": {"name": "attentivefp", "profile": "attentivefp_legacy_bace"},
        "training": {"epochs": 2, "device": "cpu"},
        "task": {
            "type": "binary_classification",
            "loss": "bce_with_logits",
            "metrics": ["roc_auc", "average_precision"],
            "target_scaling": False,
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["tune", "--config", str(config_path)]) == 0
    root = tmp_path / "classification"
    assert not list(root.rglob("test_predictions.csv"))
    assert main(["lock-selection", "--run-root", str(root)]) == 0
    assert (
        main(["evaluate-locked", "--selection", str(root / "selection.lock.json")]) == 0
    )
    evaluation = json.loads(
        (root / "evaluation/evaluation.json").read_text(encoding="utf-8")
    )
    assert (
        evaluation["completed_run_count"] == 2 and evaluation["failed_run_count"] == 0
    )
    for prediction in (root / "evaluation").glob("*/seed_*/test_predictions.csv"):
        with prediction.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 2
        assert all(0 <= float(row["prediction"]) <= 1 for row in rows)


def test_native_profiles_survive_tune_lock_evaluate(tmp_path):
    spec = next(spec for spec in MOLECULENET_DATASETS if spec.name == "esol")
    data_path = write_moleculenet_fixture(spec, tmp_path / "data.csv")
    raw = {
        "experiment": {"name": "native", "output_dir": str(tmp_path), "seeds": [3, 7]},
        "data": {
            "path": str(data_path),
            "split": "predefined",
            "split_column": "split",
            "target_columns": list(spec.target_columns),
        },
        "models": ["dmpnn", "attentivefp"],
        "model_overrides": {
            "dmpnn": {
                "profile": "chemprop_2_2_3_v2",
                "training": {
                    "scheduler_parameters": {
                        "warmup_epochs": 0,
                        "max_lr": 1e-3,
                        "final_lr": 1e-4,
                    }
                },
            },
            "attentivefp": {"profile": "attentivefp_legacy_esol"},
        },
        "training": {"epochs": 2, "batch_size": 2, "device": "cpu"},
        "task": {"target_scaling": False},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    result = run_benchmark(load_config(path), phase="tune")
    assert not result.failed
    assert len(result.completed) == 4
    for directory in result.completed:
        assert not (directory / "test_history.csv").exists()
        checkpoint = load_checkpoint(directory / "best.ckpt")
        steps = int(
            next(iter(checkpoint["optimizer_state_dict"]["state"].values()))["step"]
        )
        assert steps == (checkpoint["epoch"] + 1) * 3
    locked = lock_selection(tmp_path / "native")
    evaluated = evaluate_locked(locked)
    payload = json.loads(evaluated.summary_path.read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert len(payload["runs"]) == 4


def test_describe_profile_cli_exposes_native_contract(capsys):
    assert (
        main(
            [
                "describe-model",
                "--model",
                "attentivefp",
                "--profile",
                "attentivefp_legacy_lipo",
                "--format",
                "json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert "attentivefp_x" in payload["required_batch_fields"]
    assert payload["method"]["profile_id"] == "attentivefp_legacy_lipo"


def test_best_optimizer_and_scheduler_match_best_epoch():
    class GraphLinear(torch.nn.Linear):
        def forward(self, batch):
            return super().forward(batch.x)

    model = GraphLinear(1, 1)
    sample = Data(
        x=torch.ones(1, 1),
        y=torch.zeros(1, 1),
        y_mask=torch.ones(1, 1, dtype=torch.bool),
        sample_id=torch.tensor([0]),
        smiles="C",
    )
    loader = DataLoader([sample], batch_size=1)
    loaders = TrainingLoaders(train=loader, train_eval=loader, validation=loader)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)

    def force_later_divergence(record):
        if record.epoch == 0:
            with torch.no_grad():
                model.weight.fill_(100.0)

    result = fit(
        model,
        loaders,
        optimizer,
        RegressionTaskAdapter(),
        epochs=2,
        patience=None,
        callbacks=[force_later_divergence],
        scheduler=scheduler,
        device="cpu",
    )
    assert result.best_epoch == 0
    assert result.best_scheduler_state_dict["last_epoch"] == 1
    assert scheduler.state_dict()["last_epoch"] == 2
    assert (
        int(next(iter(result.best_optimizer_state_dict["state"].values()))["step"]) == 1
    )
    assert int(next(iter(optimizer.state_dict()["state"].values()))["step"]) == 2
