"""Real source-width MolCLR training and locked evaluation through the shared CLI."""

import csv
import json
import shutil
from dataclasses import replace

import pytest
import torch
import yaml
from molclr_oracle import source_path

from molgnn.checkpointing import load_checkpoint
from molgnn.cli import main
from molgnn.config import ModelOverrideConfig
from molgnn.models.molclr_2022.profiles import molclr_profiles
from molgnn.moleculenet_smoke import (
    MOLECULENET_DATASETS,
    build_smoke_config,
    write_moleculenet_fixture,
)
from molgnn.runner import run_benchmark


@pytest.fixture(scope="module", autouse=True)
def runtime():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def source_parameters(variant):
    return {
        "pretrained_checkpoint": str(
            source_path(f"ckpt/pretrained_{variant}/checkpoints/model.pth")
        )
    }


@pytest.mark.parametrize("variant", ("gin", "gcn"))
@pytest.mark.parametrize(
    "dataset",
    [spec for spec in MOLECULENET_DATASETS if len(spec.target_columns) == 1],
    ids=lambda spec: spec.name,
)
def test_source_finetuning_on_supported_single_target_schemas(
    variant, dataset, tmp_path
):
    fixture = write_moleculenet_fixture(dataset, tmp_path / "data.csv")
    name = f"molclr_{variant}"
    profile = molclr_profiles(variant)[
        0 if dataset.task_type == "binary_classification" else 1
    ]
    config = build_smoke_config(
        dataset,
        fixture_path=fixture,
        output_dir=tmp_path,
        model_names=[name],
        epochs=1,
        device="cpu",
        seed=19,
    )
    config = replace(
        config,
        task=replace(config.task, target_scaling=False),
        model_overrides={
            name: ModelOverrideConfig(
                parameters=source_parameters(variant),
                profile=profile.name,
                training={"epochs": 1},
            )
        },
    )
    result = run_benchmark(config)
    assert not result.failed and len(result.completed) == 1
    run = result.completed[0]
    method = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))[
        "method"
    ]
    assert method["profile_id"] == profile.name
    assert method["initialization"]["pretrained_weights_verified"] is True
    assert method["parameters"]["emb_dim"] == 300
    assert method["parameters"]["feat_dim"] == 512
    assert method["source_deviations"]["training.epochs"]["effective"] == 1
    checkpoint = load_checkpoint(run / "best.ckpt")
    assert [
        group["lr"] for group in checkpoint["optimizer_state_dict"]["param_groups"]
    ] == [1e-4, 5e-4]


@pytest.mark.parametrize("variant", ("gin", "gcn"))
@pytest.mark.parametrize("dataset_name", ("bace", "esol"))
def test_source_profile_cli_tune_lock_evaluate(variant, dataset_name, tmp_path):
    dataset = next(spec for spec in MOLECULENET_DATASETS if spec.name == dataset_name)
    fixture = write_moleculenet_fixture(dataset, tmp_path / "data.csv")
    classification = dataset.task_type == "binary_classification"
    profile = molclr_profiles(variant)[0 if classification else 1]
    original = source_parameters(variant)["pretrained_checkpoint"]
    initial = tmp_path / "initial.pth"
    shutil.copyfile(original, initial)
    config = {
        "experiment": {
            "name": "molclr_source",
            "output_dir": str(tmp_path),
            "seeds": [3, 7],
        },
        "data": {
            "path": str(fixture),
            "split": "predefined",
            "split_column": "split",
            "target_columns": list(dataset.target_columns),
        },
        "model": {
            "name": f"molclr_{variant}",
            "profile": profile.name,
            "parameters": {"pretrained_checkpoint": str(initial)},
        },
        "training": {"epochs": 2, "device": "cpu"},
        "task": {
            "type": dataset.task_type,
            "loss": "bce_with_logits" if classification else "mse",
            "metrics": ["roc_auc"] if classification else ["rmse"],
            "target_scaling": False,
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["tune", "--config", str(path)]) == 0
    root = tmp_path / "molclr_source"
    assert not list(root.rglob("test_predictions.csv"))
    with initial.open("ab") as stream:
        stream.write(b"changed")
    assert main(["lock-selection", "--run-root", str(root)]) == 2
    shutil.copyfile(original, initial)
    assert main(["lock-selection", "--run-root", str(root)]) == 0
    initial.rename(tmp_path / "archived.pth")
    assert (
        main(["evaluate-locked", "--selection", str(root / "selection.lock.json")]) == 0
    )
    result = json.loads(
        (root / "evaluation/evaluation.json").read_text(encoding="utf-8")
    )
    assert result["completed_run_count"] == 2 and result["failed_run_count"] == 0
    predictions = list((root / "evaluation").glob("*/seed_*/test_predictions.csv"))
    assert len(predictions) == 2
    for path in predictions:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 2
        if classification:
            assert all(0 <= float(row["prediction"]) <= 1 for row in rows)
