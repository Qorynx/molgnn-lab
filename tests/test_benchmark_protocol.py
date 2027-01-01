"""Integration regressions for test isolation and immutable benchmark identity."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from molgnn.artifacts import ArtifactError
from molgnn.cli import main
from molgnn.config import load_config
from molgnn.locked_evaluation import evaluate_locked
from molgnn.metrics import binary_classification_metrics
from molgnn.provenance import ProvenanceError, file_hash, read_json_object
from molgnn.runner import run_benchmark
from molgnn.selection import lock_selection, verify_selection


def _config(directory: Path, *, classification: bool = False) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    molecules = ["CC", "CCC", "CO", "CN", "CCO", "CCN", "CCCO", "CCCN"]
    labels = [0, 1, 0, 1, 0, 1, 0, 1] if classification else list(range(8))
    data = directory / "data.csv"
    with data.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["smiles", "target", "split"])
        for index, (smiles, label) in enumerate(zip(molecules, labels, strict=True)):
            split = "train" if index < 4 else "validation" if index < 6 else "test"
            writer.writerow([smiles, label, split])
    config = {
        "experiment": {"name": "cohort", "seeds": [7, 8], "output_dir": str(directory)},
        "data": {"path": str(data), "split": "predefined", "split_column": "split"},
        "models": ["dmpnn", "attentivefp"],
        "model_overrides": {
            "dmpnn": {"parameters": {"hidden_dim": 8, "depth": 2, "dropout": 0.0}},
            "attentivefp": {"parameters": {"hidden_dim": 8, "dropout": 0.0}},
        },
        "training": {"epochs": 1, "batch_size": 4, "patience": 1, "device": "cpu"},
    }
    if classification:
        config["task"] = {
            "type": "binary_classification",
            "loss": "bce_with_logits",
            "target_scaling": False,
            "metrics": ["roc_auc", "average_precision"],
        }
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def campaign(tmp_path_factory) -> Path:
    path = _config(tmp_path_factory.mktemp("tuned"))
    assert main(["tune", "--config", str(path)]) == 0
    return path.parent / "cohort"


@pytest.fixture
def copied_campaign(campaign: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(campaign, tmp_path / "cohort"))


def test_tune_lock_evaluate_uses_frozen_cohort(
    copied_campaign: Path, monkeypatch
) -> None:
    root = copied_campaign
    manifests = list(root.glob("*/seed_*/run_manifest.json"))
    assert len(manifests) == 4
    assert not list(root.rglob("test_predictions.csv"))
    aggregate = read_json_object(root / "aggregate_metrics.json")
    assert aggregate["protocol"]["evaluated_split"] == "validation"
    for name, method in aggregate["models"].items():
        assert method["metrics"]["rmse"]["count"] == 2
        for entry in method["runs"]:
            directory = root / name / f"seed_{entry['seed']:03d}"
            history = read_json_object(directory / "run_results.json")["training"][
                "epochs"
            ]
            selected = history[entry["checkpoint_epoch"] - 1]
            expected = selected["metrics"]["val_rmse/target"]
            assert entry["metrics"]["rmse/target"] == pytest.approx(expected)
            assert entry["metrics"]["rmse"] == pytest.approx(expected)
            assert "train_rmse" not in entry["metrics"]
    assert main(["lock-selection", "--run-root", str(root)]) == 0

    def forbidden(*args, **kwargs):
        raise AssertionError("Final evaluation must not train or regenerate splits")

    monkeypatch.setattr("molgnn.execution.fit", forbidden)
    monkeypatch.setattr("molgnn.run_preparation.make_split", forbidden)
    assert (
        main(["evaluate-locked", "--selection", str(root / "selection.lock.json")]) == 0
    )
    result = read_json_object(root / "evaluation/evaluation.json")
    assert result["completed_run_count"] == 4
    assert result["failed_run_count"] == 0
    prediction = next((root / "evaluation").glob("*/seed_*/test_predictions.csv"))
    with prediction.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["sample_id"] for row in rows] == ["6", "7"]
    assert all(row["score_type"] == "regression" for row in rows)
    verify_selection(root / "selection.lock.json")
    before = file_hash(root / "evaluation/evaluation.json")
    with pytest.raises(ArtifactError, match="already exists"):
        evaluate_locked(root / "selection.lock.json")
    assert file_hash(root / "evaluation/evaluation.json") == before


def test_lock_rejects_test_predictions_in_tuning(copied_campaign):
    predictions = copied_campaign / "dmpnn/seed_007/test_predictions.csv"
    predictions.write_text("sample_id,prediction\n", encoding="utf8")
    with pytest.raises(ProvenanceError, match="untested"):
        lock_selection(copied_campaign)


def test_evaluation_checks_device_before_test(copied_campaign, monkeypatch):
    selection = lock_selection(copied_campaign)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("torch.get_num_threads", lambda: 999)
    with pytest.raises(ProvenanceError, match="hardware"):
        evaluate_locked(selection)
    assert not (copied_campaign / "evaluation").exists()


def test_lock_rejects_incomplete_cohort(copied_campaign: Path) -> None:
    status = next(copied_campaign.glob("*/seed_*/status.json"))
    status.write_text('{"status":"failed"}', encoding="utf-8")
    with pytest.raises(ProvenanceError, match="has not completed"):
        lock_selection(copied_campaign)


def test_locked_checkpoint_tampering_is_detected_before_test(
    copied_campaign: Path,
) -> None:
    lock = lock_selection(copied_campaign)
    checkpoint = next(copied_campaign.glob("*/seed_*/best.ckpt"))
    with checkpoint.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ProvenanceError, match="Locked artifact changed"):
        evaluate_locked(lock)
    assert not (copied_campaign / "evaluation").exists()


def test_changed_dataset_is_rejected_before_test(copied_campaign: Path) -> None:
    lock = lock_selection(copied_campaign)
    manifest = read_json_object(
        next(copied_campaign.glob("*/seed_*/run_manifest.json"))
    )
    data = Path(manifest["config"]["data"]["path"])
    original = data.read_bytes()
    try:
        data.write_bytes(original.replace(b"CCCN,7", b"CCCN,999"))
        with pytest.raises(ProvenanceError, match="Dataset content/cohort changed"):
            evaluate_locked(lock)
        assert not (copied_campaign / "evaluation").exists()
    finally:
        data.write_bytes(original)


def test_existing_campaign_is_preserved(campaign: Path) -> None:
    before = {path: file_hash(path) for path in campaign.rglob("*") if path.is_file()}
    with pytest.raises(ArtifactError, match="already exists"):
        run_benchmark(load_config(campaign.parent / "config.yaml"), phase="tune")
    assert before == {
        path: file_hash(path) for path in campaign.rglob("*") if path.is_file()
    }


def test_training_strategy_never_receives_test_loader(
    tmp_path: Path, monkeypatch
) -> None:
    from molgnn import execution

    original = execution._fit_with_strategy
    calls = []

    def checked(run, model, loaders, *args, **kwargs):
        assert not hasattr(loaders, "test")
        calls.append(True)
        return original(run, model, loaders, *args, **kwargs)

    monkeypatch.setattr(execution, "_fit_with_strategy", checked)
    config = load_config(_config(tmp_path, classification=True))
    result = run_benchmark(config, phase="tune")
    assert len(calls) == 4 and not result.failed
    evaluation = evaluate_locked(lock_selection(tmp_path / "cohort"))
    assert evaluation.completed == 4 and evaluation.failed == 0


def test_graph_preparation_respects_phase_and_reuses_each_view_across_seeds(
    tmp_path: Path, monkeypatch
) -> None:
    from molgnn import run_preparation

    config = load_config(_config(tmp_path))
    original = run_preparation.get_graph_transform
    visited = []

    def trace(name):
        transform = original(name)
        if transform is None:
            return None

        def apply(sample):
            visited.append(int(sample.sample_id.item()))
            return transform(sample)

        return apply

    monkeypatch.setattr(run_preparation, "get_graph_transform", trace)
    result = run_benchmark(config, phase="tune")
    assert len(result.completed) == 4 and not result.failed
    assert set(visited) == set(range(6))
    root = tmp_path / "cohort"
    plan = read_json_object(root / "benchmark_plan.json")
    assert (
        len({method["representation_id"] for method in plan["methods"].values()}) == 2
    )
    selection = lock_selection(root)
    visited.clear()
    assert evaluate_locked(selection).completed == 4
    assert sorted(visited) == [6, 7]


def test_equivalent_smiles_cannot_cross_tuning_partitions(tmp_path: Path) -> None:
    path = _config(tmp_path)
    data = tmp_path / "data.csv"
    data.write_text(
        data.read_text(encoding="utf-8").replace("CCCN,7", "OCC,7"), encoding="utf-8"
    )
    with pytest.raises(ProvenanceError, match="Chemical identity overlap"):
        run_benchmark(load_config(path), phase="tune")


def test_average_precision_alias_preserves_historical_metric() -> None:
    values = binary_classification_metrics(
        torch.tensor([[2.0], [1.0], [0.0]]), torch.tensor([[1.0], [0.0], [1.0]])
    )
    assert values["average_precision"] == pytest.approx(5 / 6)
    assert values["prc_auc"] == values["average_precision"]


def test_cohort_cannot_be_reduced_after_tuning(copied_campaign: Path) -> None:
    path = copied_campaign / "benchmark_plan.json"
    plan = read_json_object(path)
    plan["models"].pop()
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ProvenanceError, match="plan changed"):
        lock_selection(copied_campaign)


def test_resume_preserves_attempts_and_reuses_completed_seeds(tmp_path, monkeypatch):
    from molgnn import runner

    path = _config(tmp_path)
    initial = load_config(path)
    original = runner._run_model_seed
    executed = []

    def interrupt_once(run):
        executed.append((run.model_spec.name, run.resolved_run.seed))
        if len(executed) == 2:
            raise KeyboardInterrupt
        return original(run)

    monkeypatch.setattr(runner, "_run_model_seed", interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(initial, phase="tune")
    root = tmp_path / "cohort"
    first = root / "dmpnn/seed_007/best.ckpt"
    original_hash = file_hash(first)
    original_bytes = first.read_bytes()
    first.write_bytes(original_bytes + b"changed")
    with pytest.raises(ProvenanceError, match="artifacts changed"):
        run_benchmark(initial, phase="tune", resume=True)
    first.write_bytes(original_bytes)
    changed = yaml.safe_load(path.read_text(encoding="utf-8"))
    changed["training"]["batch_size"] = 2
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    assert main(["tune", "--config", str(path), "--resume"]) == 2
    assert len(executed) == 2
    changed["training"]["batch_size"] = 4
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    assert main(["tune", "--config", str(path), "--resume"]) == 0
    assert file_hash(first) == original_hash
    assert executed.count(("dmpnn", 7)) == 1
    assert executed.count(("dmpnn", 8)) == 2
    assert len(executed) == 5
    attempts = read_json_object(root / "aggregate_metrics.json")["attempts"]
    assert [item["status"] for item in attempts] == [
        "completed",
        "interrupted",
        "completed",
        "completed",
        "completed",
    ]
    assert all(item["seconds"] >= 0 for item in attempts)
    assert attempts[1]["directory"] != attempts[2]["directory"]
    locked = lock_selection(root)
    assert evaluate_locked(locked).completed == 4
    assert main(["tune", "--config", str(path), "--resume"]) == 2


def test_evaluation_resume_keeps_completed_prediction_files(
    copied_campaign, monkeypatch
):
    from molgnn import locked_evaluation

    lock = lock_selection(copied_campaign)
    original = locked_evaluation._evaluate_run
    calls = []

    def interrupt_once(root, destination, run, shared, **view):
        calls.append(run["run_id"])
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(root, destination, run, shared, **view)

    monkeypatch.setattr(locked_evaluation, "_evaluate_run", interrupt_once)
    with pytest.raises(KeyboardInterrupt):
        evaluate_locked(lock)
    directory = copied_campaign / "evaluation"
    prediction = next(directory.rglob("test_predictions.csv"))
    before = file_hash(prediction)
    original_bytes = prediction.read_bytes()
    prediction.write_bytes(original_bytes + b"changed")
    with pytest.raises(ProvenanceError, match="predictions changed"):
        evaluate_locked(lock, resume=True)
    prediction.write_bytes(original_bytes)
    assert main(["evaluate-locked", "--selection", str(lock), "--resume"]) == 0
    assert len(calls) == 5 and calls.count(calls[0]) == 1
    assert file_hash(prediction) == before
    result = read_json_object(directory / "evaluation.json")
    assert result["completed_run_count"] == 4
    assert main(["evaluate-locked", "--selection", str(lock), "--resume"]) == 2


def test_duplicate_entity_is_audited_without_silently_changing_training_rows(tmp_path):
    path = _config(tmp_path)
    data = tmp_path / "data.csv"
    with data.open("a", encoding="utf8") as stream:
        stream.write("C(C),9,train\n")
    run_benchmark(load_config(path), phase="tune")
    plan = read_json_object(tmp_path / "cohort/benchmark_plan.json")
    assert len(plan["dataset"]["records"]) == 9
    assert plan["dataset"]["duplicate_entities"] == {"CC": [0, 8]}
    assert plan["target_support"]["7"]["target"]["conflicting_train_entities"] == 1
    assert plan["target_support"]["7"]["target"]["observed_train_labels"] == 5


def test_evaluation_failure_remains_in_planned_denominator(
    copied_campaign: Path, monkeypatch
) -> None:
    from molgnn import locked_evaluation

    original = locked_evaluation._evaluate_run

    def fail_one(root, destination, run, shared, **view):
        if run["model"] == "dmpnn" and run["seed"] == 7:
            raise RuntimeError("intentional inference failure")
        return original(root, destination, run, shared, **view)

    monkeypatch.setattr(locked_evaluation, "_evaluate_run", fail_one)
    result = evaluate_locked(lock_selection(copied_campaign))
    assert result.completed == 3 and result.failed == 1
    summary = read_json_object(result.summary_path)
    assert summary["status"] == "partial" and summary["planned_run_count"] == 4
    assert len(summary["runs"]) == 4
    assert summary["runs"][0]["error_message"] == "intentional inference failure"


def test_method_identity_includes_training_recipe() -> None:
    from molgnn.methods import resolve_method_manifest
    from molgnn.models.registration import register_builtin_models
    from molgnn.registry import (
        BuildContext,
        available_models,
        get_model_spec,
        resolve_model_parameters,
    )

    register_builtin_models()
    manifests = []
    for name in available_models():
        spec = get_model_spec(name)
        parameters = resolve_model_parameters(spec, {}, BuildContext(153, 14, 2))
        first = resolve_method_manifest(
            spec, parameters, "canonical_v1", {"learning_rate": 0.001}
        )
        second = resolve_method_manifest(
            spec, parameters, "canonical_v1", {"learning_rate": 0.01}
        )
        assert first["method_id"] != second["method_id"]
        assert first["source_certified"] is False
        manifests.append(first["method_id"])
    assert len(set(manifests)) == len(available_models())


def test_geometry_and_split_seed_are_preserved_through_final_evaluation(
    tmp_path: Path,
) -> None:
    path = _config(tmp_path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["models"] = ["schnet"]
    config["model_overrides"] = {
        "schnet": {
            "parameters": {"hidden_dim": 8, "num_interactions": 1, "num_filters": 8}
        }
    }
    config["data"].update(
        {
            "split": "random",
            "split_column": None,
            "split_seed": 33,
            "split_ratios": [0.5, 0.25, 0.25],
        }
    )
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    result = run_benchmark(load_config(path), phase="tune")
    assert not result.failed and len(result.completed) == 2
    manifests = [
        read_json_object(directory / "run_manifest.json")
        for directory in result.completed
    ]
    assert {manifest["config"]["resolved_split_seed"] for manifest in manifests} == {33}
    assert len({manifest["partition_id"] for manifest in manifests}) == 1
    assert all(
        manifest["config"]["geometry"]["generated_count"] == 8 for manifest in manifests
    )
    final = evaluate_locked(lock_selection(tmp_path / "cohort"))
    assert final.completed == 2 and final.failed == 0
