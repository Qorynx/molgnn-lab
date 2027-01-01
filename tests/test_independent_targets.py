"""Independent models retain shared splits, target identity and the locked-test firewall."""

from __future__ import annotations

import csv
import json
from dataclasses import replace

import pytest
import torch
import yaml
from molclr_oracle import source_path

from molgnn.checkpointing import load_checkpoint
from molgnn.cli import main
from molgnn.config import ModelOverrideConfig
from molgnn.dataset import build_dataloaders
from molgnn.locked_evaluation import evaluate_locked
from molgnn.models.molclr_2022.profiles import molclr_profiles
from molgnn.moleculenet_smoke import (
    MOLECULENET_DATASETS,
    build_smoke_config,
    write_moleculenet_fixture,
)
from molgnn.provenance import ProvenanceError, content_hash, read_json_object
from molgnn.runner import run_benchmark
from molgnn.selection import lock_selection, verify_selection
from molgnn.target_bundle import target_entries
from molgnn.target_views import project_targets


@pytest.fixture(scope="module", autouse=True)
def runtime():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_config(tmp_path, dataset_name="clintox", variant="gin", *, native_width=False):
    dataset = next(spec for spec in MOLECULENET_DATASETS if spec.name == dataset_name)
    fixture = write_moleculenet_fixture(dataset, tmp_path / "data.csv")
    name = f"molclr_{variant}"
    profile = molclr_profiles(variant)[
        0 if dataset.task_type == "binary_classification" else 1
    ]
    parameters = (
        {
            "pretrained_checkpoint": str(
                source_path(f"ckpt/pretrained_{variant}/checkpoints/model.pth")
            )
        }
        if native_width
        else {"initialization": "scratch", "emb_dim": 8, "feat_dim": 16, "num_layer": 2}
    )
    config = build_smoke_config(
        dataset,
        fixture_path=fixture,
        output_dir=tmp_path,
        model_names=[name],
        epochs=1,
        device="cpu",
        seed=19,
    )
    return replace(
        config,
        task=replace(config.task, target_scaling=False),
        model_overrides={
            name: ModelOverrideConfig(
                parameters=parameters, profile=profile.name, training={"epochs": 1}
            )
        },
    )


def campaign(config, *, phase="tune"):
    result = run_benchmark(config, phase=phase)
    assert not result.failed and len(result.completed) == len(config.models)
    return result, result.completed[0]


@pytest.mark.parametrize("variant", ("gin", "gcn"))
def test_full_source_width_targets_match_independent_scalar_runs(tmp_path, variant):
    config = make_config(tmp_path, variant=variant, native_width=True)
    result, parent = campaign(config)
    manifest = read_json_object(parent / "run_manifest.json")
    with config.data.path.open(newline="", encoding="utf-8") as stream:
        source_rows = list(csv.DictReader(stream))
    entries = target_entries(parent, manifest)
    assert len(entries) == 2
    assert not list(parent.rglob("test_predictions.csv"))
    for index, entry in enumerate(entries):
        scalar = replace(
            config,
            experiment=replace(config.experiment, name=f"scalar_{index}"),
            data=replace(config.data, target_columns=(entry["target"],)),
        )
        _, directory = campaign(scalar)
        actual = load_checkpoint(parent / entry["directory"] / "best.ckpt")
        expected = load_checkpoint(directory / "best.ckpt")
        for key, value in expected["model_state_dict"].items():
            torch.testing.assert_close(
                actual["model_state_dict"][key], value, rtol=0, atol=0
            )
        child = read_json_object(parent / entry["directory"] / "run_manifest.json")
        assert child["partition_id"] == manifest["partition_id"]
        assert child["dataset_release_id"] == manifest["dataset_release_id"]
        assert (
            child["config"]["training_indices"]
            == expected["resolved_config"]["training_indices"]
        )
        assert child["config"]["training_indices"] == [
            row_index
            for row_index, row in enumerate(source_rows)
            if row["split"] == "train" and row[entry["target"]] != ""
        ]
    root = result.aggregate_path.parent
    lock = lock_selection(root)
    evaluation = evaluate_locked(lock)
    assert evaluation.completed == 1 and evaluation.failed == 0
    summary = read_json_object(evaluation.summary_path)["runs"][0]
    assert summary["target_order"] == list(config.data.target_columns)
    assert set(summary["checkpoint_epochs"]) == set(config.data.target_columns)
    assert summary["checkpoint_epoch"] is None
    assert (
        read_json_object(result.aggregate_path)["models"][f"molclr_{variant}"][
            "checkpoint_selection"
        ]["artifact"]
        == "target_runs.json"
    )


def test_joint_and_independent_models_share_cohort_and_lock(tmp_path):
    config = make_config(tmp_path)
    from molgnn.moleculenet_smoke import SMOKE_MODEL_PARAMETERS

    config = replace(
        config,
        models=("molclr_gin", "dmpnn"),
        model_overrides={
            **config.model_overrides,
            "dmpnn": ModelOverrideConfig(
                parameters=SMOKE_MODEL_PARAMETERS["dmpnn"], training={"epochs": 1}
            ),
        },
    )
    result, _ = campaign(config)
    manifests = [
        read_json_object(path / "run_manifest.json") for path in result.completed
    ]
    assert len({manifest["partition_id"] for manifest in manifests}) == 1
    assert len({manifest["dataset_release_id"] for manifest in manifests}) == 1
    root = result.aggregate_path.parent
    lock = lock_selection(root)
    locked = read_json_object(lock)
    assert len(locked["runs"]) == 2
    assert sum(name.endswith("best.ckpt") for name in locked["files"]) == 3
    assert not list(root.rglob("test_predictions.csv"))
    assert evaluate_locked(lock).completed == 2
    with (root / "evaluation/molclr_gin/seed_019/test_predictions.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and all(
        len(json.loads(row["prediction"])) == 2 for row in rows
    )


@pytest.mark.parametrize("tamper", ("order", "missing", "checkpoint"))
def test_incomplete_or_misordered_targets_cannot_be_locked(tmp_path, tamper):
    config = make_config(tmp_path)
    result, parent = campaign(config)
    bundle_path = parent / "target_runs.json"
    bundle = read_json_object(bundle_path)
    if tamper == "checkpoint":
        path = parent / bundle["targets"][0]["directory"] / "best.ckpt"
        path.write_bytes(path.read_bytes() + b"changed")
    else:
        if tamper == "order":
            bundle["targets"].reverse()
        else:
            bundle["targets"].pop()
        bundle["bundle_id"] = content_hash(
            {key: value for key, value in bundle.items() if key != "bundle_id"}
        )
        bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    with pytest.raises(ProvenanceError, match="target|checkpoint"):
        lock_selection(result.aggregate_path.parent)
    assert not list(parent.rglob("test_predictions.csv"))


def test_child_artifacts_are_frozen_after_lock(tmp_path):
    result, parent = campaign(make_config(tmp_path))
    lock = lock_selection(result.aggregate_path.parent)
    bundle = read_json_object(parent / "target_runs.json")
    path = parent / bundle["targets"][0]["directory"] / "config.yaml"
    path.write_text(path.read_text() + "\n# modified\n", encoding="utf-8")
    with pytest.raises(ProvenanceError, match="Locked artifact changed"):
        verify_selection(lock)


def test_failed_child_keeps_whole_parent_incomplete(tmp_path, monkeypatch):
    from molgnn import execution

    original = execution._run_model_seed

    def fail_second(run, **kwargs):
        projection = run.shared.metadata.get("target_projection")
        if projection is not None and projection["index"] == 1:
            raise RuntimeError("deliberate second-target failure")
        return original(run, **kwargs)

    monkeypatch.setattr(execution, "_run_model_seed", fail_second)
    result = run_benchmark(make_config(tmp_path), phase="tune")
    assert not result.completed and len(result.failed) == 1
    root = result.aggregate_path.parent
    assert (
        read_json_object(root / "molclr_gin/seed_019/status.json")["status"] == "failed"
    )
    with pytest.raises(ProvenanceError, match="entire planned cohort"):
        lock_selection(root)
    assert not list(root.rglob("test_predictions.csv"))


@pytest.mark.parametrize("variant", ("gin", "gcn"))
def test_source_mae_multitarget_cli_with_shared_scaling(tmp_path, variant):
    dataset = replace(
        next(spec for spec in MOLECULENET_DATASETS if spec.name == "esol"),
        name="two_target_regression",
        num_targets=2,
    )
    fixture = write_moleculenet_fixture(dataset, tmp_path / "data.csv")
    names = list(dataset.target_columns)
    with fixture.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    for index, row in enumerate(rows):
        row[names[1]] = 10 * float(row[names[1]]) + 5
        if index == 1:
            row[names[0]] = ""
    with fixture.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    config = {
        "experiment": {"name": "mae_targets", "output_dir": str(tmp_path), "seed": 19},
        "data": {
            "path": str(fixture),
            "split": "predefined",
            "split_column": "split",
            "target_columns": names,
        },
        "model": {
            "name": f"molclr_{variant}",
            "profile": f"molclr_3d3bc19_{variant}_mae",
            "parameters": {
                "pretrained_checkpoint": str(
                    source_path(f"ckpt/pretrained_{variant}/checkpoints/model.pth")
                )
            },
        },
        "training": {"epochs": 2, "device": "cpu"},
        "task": {"type": "regression", "loss": "mse", "target_scaling": True},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["tune", "--config", str(path)]) == 0
    root = tmp_path / "mae_targets"
    parent = root / f"molclr_{variant}" / "seed_019"
    manifest = read_json_object(parent / "run_manifest.json")
    selected_epochs = {}
    for entry in target_entries(parent, manifest):
        child = parent / entry["directory"]
        checkpoint = load_checkpoint(child / "best.ckpt")
        snapshot = checkpoint["resolved_config"]
        assert snapshot["training_objective"]["loss"] == "mae"
        assert snapshot["task"]["loss"] == "mse"
        observed = [
            float(rows[index][entry["target"]])
            for index in snapshot["training_indices"]
        ]
        assert checkpoint["target_scaler_state"]["mean"] == pytest.approx(
            [sum(observed) / len(observed)]
        )
        selected_epochs[entry["target"]] = checkpoint["epoch"] + 1
    assert not list(root.rglob("test_predictions.csv"))
    assert main(["lock-selection", "--run-root", str(root)]) == 0
    assert (
        main(["evaluate-locked", "--selection", str(root / "selection.lock.json")]) == 0
    )
    summary = read_json_object(root / "evaluation/evaluation.json")
    assert summary["completed_run_count"] == 1 and summary["failed_run_count"] == 0
    assert summary["runs"][0]["checkpoint_epochs"] == selected_epochs
    assert summary["runs"][0]["target_order"] == names


def test_target_combination_preserves_masks_units_and_sample_order():
    from molgnn.evaluator import EvaluationResult
    from molgnn.target_evaluation import combine_target_results

    first = EvaluationResult(
        loss=4.0,
        metrics={},
        sample_count=2,
        valid_target_count=1,
        predictions=torch.tensor([[3.0], [7.0]]),
        targets=torch.tensor([[1.0], [0.0]]),
        mask=torch.tensor([[True], [False]]),
        logits=torch.tensor([[3.0], [7.0]]),
        sample_ids=torch.tensor([41, 57]),
        smiles=("CC", "CCO"),
    )
    second = replace(
        first,
        loss=1.0,
        valid_target_count=2,
        predictions=torch.tensor([[10.0], [20.0]]),
        targets=torch.tensor([[9.0], [19.0]]),
        mask=torch.tensor([[True], [True]]),
        logits=torch.tensor([[10.0], [20.0]]),
    )
    result = combine_target_results([first, second], ("small", "large"))
    assert result.loss == 2.0
    assert result.metrics["rmse"] == 1.5
    assert result.valid_target_count == 3
    torch.testing.assert_close(
        result.predictions, torch.tensor([[3.0, 10.0], [7.0, 20.0]])
    )
    with pytest.raises(ProvenanceError, match="identities"):
        combine_target_results(
            [first, replace(second, sample_ids=second.sample_ids.flip(0))],
            ("small", "large"),
        )


def test_source_mae_objective_is_independent_of_shared_evaluation_loss():
    from molgnn.models.base import ModelTrainingOutput
    from molgnn.tasks import RegressionTaskAdapter

    objective = molclr_profiles("gin")[2].objective.fit({"target": {}})
    output = ModelTrainingOutput(torch.tensor([[2.0]], requires_grad=True))
    loss = objective(
        output,
        torch.zeros(1, 1),
        torch.ones(1, 1, dtype=torch.bool),
        RegressionTaskAdapter(loss_name="mse"),
    )
    assert loss.loss.item() == 2.0
    loss.loss.backward()
    assert output.prediction.grad.item() == 1.0


def test_target_projection_and_training_subset_preserve_shared_data():
    from test_molclr_source import native_batch

    from molgnn.dataset import PreparedDataset
    from molgnn.splits import SplitIndices

    samples = native_batch().to_data_list()
    for index, sample in enumerate(samples):
        sample.y = torch.tensor([[float(index % 2), 1.0]])
        sample.y_mask = torch.tensor([[index != 1, True]])
    prepared = PreparedDataset(tuple(samples))
    projected = project_targets(prepared, 0)
    assert type(projected[0]) is type(samples[0])
    assert samples[0].y.shape == (1, 2)
    splits = SplitIndices((0, 1, 2), (3,), (4, 5))
    loaders = build_dataloaders(
        projected, splits, 3, 19, include_test=False, train_indices=(0, 2)
    )
    assert [int(sample.sample_id) for sample in loaders.train.dataset] == [0, 2]
    with pytest.raises(ValueError, match="subset"):
        build_dataloaders(
            projected, splits, 3, 19, include_test=False, train_indices=(0, 4)
        )


@pytest.mark.parametrize("variant", ("gin", "gcn"))
@pytest.mark.parametrize("dataset_name", [spec.name for spec in MOLECULENET_DATASETS])
def test_all_native_moleculenet_schemas_with_explicit_smoke_overrides(
    tmp_path, variant, dataset_name
):
    config = make_config(tmp_path, dataset_name=dataset_name, variant=variant)
    result, parent = campaign(config, phase="exploratory")
    manifest = read_json_object(parent / "run_manifest.json")
    assert (
        manifest["method"]["source_deviations"]["parameters.emb_dim"]["effective"] == 8
    )
    assert (
        manifest["method"]["source_deviations"]["parameters.initialization"][
            "effective"
        ]
        == "scratch"
    )
    if config.num_targets > 1:
        assert len(target_entries(parent, manifest)) == config.num_targets
    assert (parent / "test_predictions.csv").is_file()
    assert read_json_object(result.aggregate_path)["status"] == "completed"
