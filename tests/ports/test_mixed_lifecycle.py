"""Source heads and native training scales through shared tune, lock and test."""

import json

import pytest
import torch
import yaml

from molgnn.checkpointing import load_checkpoint
from molgnn.config import load_config
from molgnn.locked_evaluation import evaluate_locked
from molgnn.moleculenet_smoke import MOLECULENET_DATASETS, write_moleculenet_fixture
from molgnn.runner import run_benchmark
from molgnn.selection import lock_selection


@pytest.mark.parametrize("dataset", ["esol", "clintox"])
def test_mixed_port_tune_lock_evaluation(tmp_path, dataset):
    spec = next(item for item in MOLECULENET_DATASETS if item.name == dataset)
    fixture = write_moleculenet_fixture(spec, tmp_path / "tiny.csv")
    recipes = {
        "resgat": "resgat_2023_fixed_cip_v1",
        "hignn": f"hignn_brics_{spec.task_type}_v1",
        "ampnn": "drug_discovery_attention_ggnn_cli_v1",
        "emnn": "drug_discovery_emn_cli_v1",
    }
    task = {"loss": "mae"}
    if dataset == "esol":
        recipes["hmgnn"] = "hmgnn_qm9_cli_v1"
    else:
        task = {
            "type": spec.task_type,
            "loss": "bce_with_logits",
            "target_scaling": False,
        }
    raw = {
        "experiment": {"name": "mixed", "output_dir": str(tmp_path), "seeds": [42]},
        "data": {
            "path": str(fixture),
            "target_columns": list(spec.target_columns),
            "split": "predefined",
            "split_column": "split",
        },
        "models": list(recipes),
        "model_overrides": {
            model: {"profile": profile} for model, profile in recipes.items()
        },
        "training": {"epochs": 2, "device": "cpu", "batch_size": 3},
        "task": task,
    }
    task_kind = "regression" if dataset == "esol" else "classification"
    recipes["himnet"] = f"himnet_coupled_{task_kind}_v1"
    recipes["himol"] = (
        "himol_esol_v1" if dataset == "esol" else "himol_classification_v1"
    )
    raw["models"] = list(recipes)
    raw["model_overrides"]["himnet"] = {
        "profile": recipes["himnet"],
        "parameters": {"hidden_dim": 16, "depth": 3},
    }
    raw["model_overrides"]["himol"] = {
        "profile": recipes["himol"],
        "parameters": {"emb_dim": 16, "num_layer": 3},
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf8")
    result = run_benchmark(load_config(path), phase="tune")
    assert not result.failed, result.failed
    assert len(result.completed) == len(recipes)
    for directory in result.completed:
        assert not (directory / "test_history.csv").exists()
        checkpoint = load_checkpoint(directory / "best.ckpt")
        manifest = json.loads(
            (directory / "run_manifest.json").read_text(encoding="utf8")
        )
        method = manifest["method"]
        assert method["profile_id"] == recipes[directory.parent.name]
        assert method["recipe"]["optimization_task"]["target_scaling"] is False
        assert method["recipe"]["task"]["target_scaling"] == (dataset == "esol")
        assert method["recipe"]["task"]["loss"] == task["loss"]
        if directory.parent.name == "hignn":
            assert (
                checkpoint["scheduler_state_dict"]["last_epoch"]
                == checkpoint["epoch"] + 1
            )
        if directory.parent.name == "hmgnn":
            assert method["recipe"]["optimization_task"]["loss"] == "mae"
            assert checkpoint["optimizer_state_dict"]["param_groups"][0]["amsgrad"]
            assert checkpoint["scheduler_state_dict"]["last_epoch"] == 2 * (
                checkpoint["epoch"] + 1
            )
            assert torch.isfinite(
                checkpoint["model_state_dict"]["atom_output.mean"]
            ).all()
    evaluation = evaluate_locked(lock_selection(tmp_path / "mixed"))
    summary = json.loads(evaluation.summary_path.read_text(encoding="utf8"))
    assert summary["status"] == "completed"
    assert len(summary["runs"]) == len(recipes)
    assert len({run["support_id"] for run in summary["runs"]}) == 1
    paired = summary["comparisons"]
    assert paired["coverage"]["himnet"]["exclusions"] == [
        "predictions_depend_on_batch_companions"
    ]
    assert paired["coverage"]["himol"]["inputs"] == "connectivity"
    if dataset == "esol":
        assert paired["coverage"]["hmgnn"]["inputs"] == "geometry_generated"
    assert any(
        {pair["first"], pair["second"]} == {"ampnn", "emnn"} for pair in paired["pairs"]
    )
    for pair in paired["pairs"]:
        assert {pair["first"], pair["second"]}.isdisjoint({"himnet", "hmgnn"})
        assert set(pair["macro"]) == set(load_config(path).task.metrics)
        assert all(m["std_across_partitions"] is None for m in pair["macro"].values())
    for directory in result.completed:
        resources = json.loads((directory / "training_resources.json").read_text())
        assert (
            resources["parameter_count"] >= resources["trainable_parameter_count"] > 0
        )
        assert resources["fit_and_validation_seconds"] > 0
        assert resources["optimizer_steps"] >= resources["selected_optimizer_step"] > 0
