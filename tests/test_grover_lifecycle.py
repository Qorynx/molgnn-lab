"""Native GROVER schema coverage and source-width CLI tuning/locked evaluation."""

import csv
from dataclasses import replace

import pytest
import torch
import yaml
from grover_oracle import CHECKPOINT

from molgnn.checkpointing import load_checkpoint
from molgnn.cli import main
from molgnn.config import ModelOverrideConfig
from molgnn.models.grover_2021.profiles import grover_profiles
from molgnn.moleculenet_smoke import (
    MOLECULENET_DATASETS,
    build_smoke_config,
    write_moleculenet_fixture,
)
from molgnn.provenance import read_json_object
from molgnn.runner import run_benchmark


@pytest.fixture(scope="module", autouse=True)
def runtime():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("dataset", MOLECULENET_DATASETS, ids=lambda item: item.name)
def test_native_profile_all_moleculenet_schemas(tmp_path, dataset):
    fixture = write_moleculenet_fixture(dataset, tmp_path / "data.csv")
    profile = grover_profiles()[
        0 if dataset.task_type == "binary_classification" else 1
    ]
    config = build_smoke_config(
        dataset,
        fixture_path=fixture,
        output_dir=tmp_path,
        model_names=["grover"],
        epochs=1,
        device="cpu",
        seed=19,
    )
    config = replace(
        config,
        model_overrides={
            "grover": ModelOverrideConfig(
                profile=profile.name,
                parameters={
                    "initialization": "scratch",
                    "hidden_size": 16,
                    "ffn_hidden_size": 16,
                },
                training={
                    "epochs": 1,
                    "batch_size": 3,
                    "scheduler_parameters": {
                        **profile.training["scheduler_parameters"],
                        "warmup_epochs": 0,
                    },
                },
            ),
        },
    )
    result = run_benchmark(config)
    assert not result.failed and len(result.completed) == 1
    directory = result.completed[0]
    method = read_json_object(directory / "run_manifest.json")["method"]
    assert method["objective"]["id"] == "grover_two_heads_disagreement_v1"
    assert method["source_deviations"]["parameters.hidden_size"]["effective"] == 16
    assert read_json_object(result.aggregate_path)["status"] == "completed"
    assert (directory / "test_predictions.csv").is_file()
    with (directory / "test_predictions.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        assert len(list(csv.DictReader(stream))) == 2


@pytest.mark.parametrize("dataset_name", ("clintox", "esol"))
def test_source_width_pretrained_cli_tune_lock_evaluate(tmp_path, dataset_name):
    dataset = next(spec for spec in MOLECULENET_DATASETS if spec.name == dataset_name)
    fixture = write_moleculenet_fixture(dataset, tmp_path / "data.csv")
    with fixture.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    # Repeated train identities remain within train; 40 rows preserve source
    # batch=32 and its floor-based Noam schedule on this engineering fixture.
    training = [row for row in rows if row["split"] == "train"] * 8
    with fixture.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(training + [row for row in rows if row["split"] != "train"])
    classification = dataset.task_type == "binary_classification"
    profile = grover_profiles()[0 if classification else 1]
    config = {
        "experiment": {
            "name": "native_grover",
            "output_dir": str(tmp_path),
            "seed": 19,
        },
        "data": {
            "path": str(fixture),
            "split": "predefined",
            "split_column": "split",
            "target_columns": list(dataset.target_columns),
        },
        "model": {
            "name": "grover",
            "profile": profile.name,
            "parameters": {"pretrained_checkpoint": str(CHECKPOINT)},
        },
        "training": {"epochs": 3, "device": "cpu"},
        "task": {
            "type": dataset.task_type,
            "loss": "bce_with_logits" if classification else "mse",
            "target_scaling": not classification,
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["tune", "--config", str(path)]) == 0
    root = tmp_path / "native_grover"
    directory = root / "grover/seed_019"
    method = read_json_object(directory / "run_manifest.json")["method"]
    assert method["initialization"]["pretrained_weights_verified"] is True
    assert method["parameters"]["hidden_size"] == 800
    assert method["parameters"]["depth"] == 6
    assert set(method["source_deviations"]) == {"training.epochs"}
    checkpoint = load_checkpoint(directory / "best.ckpt")
    assert checkpoint["resolved_config"]["training"]["batch_size"] == 32
    assert checkpoint["scheduler_state_dict"] is not None
    assert not list(root.rglob("test_predictions.csv"))
    assert main(["lock-selection", "--run-root", str(root)]) == 0
    assert (
        main(["evaluate-locked", "--selection", str(root / "selection.lock.json")]) == 0
    )
    summary = read_json_object(root / "evaluation/evaluation.json")
    assert summary["completed_run_count"] == 1 and summary["failed_run_count"] == 0
    assert summary["runs"][0]["checkpoint_epoch"] == checkpoint["epoch"] + 1
    assert summary["comparisons"]["coverage"]["grover"]["exclusions"] == [
        "predictions_depend_on_batch_companions"
    ]
