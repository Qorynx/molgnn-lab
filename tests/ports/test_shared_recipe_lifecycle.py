"""Check that custom optimizers, loss scales and dataset contracts survive the public benchmark workflow."""

import json

import pytest
import yaml

from molgnn.checkpointing import load_checkpoint
from molgnn.cli import main
from molgnn.config import load_config
from molgnn.locked_evaluation import evaluate_locked
from molgnn.moleculenet_smoke import MOLECULENET_DATASETS, write_moleculenet_fixture
from molgnn.runner import run_benchmark
from molgnn.selection import lock_selection


def _benchmark(tmp_path, dataset):
    spec = next(item for item in MOLECULENET_DATASETS if item.name == dataset)
    fixture = write_moleculenet_fixture(spec, tmp_path / "tiny.csv")
    regression = dataset == "esol"
    overrides = {
        "molecular_graph_embedding": {
            "profile": "coley_solubility_v1" if regression else "coley_tox21_v1",
        },
        "trimnet_2020": {
            "profile": "trimnet_qm9_v1" if regression else "trimnet_drug_v1"
        },
        "unimol": {
            "profile": f"unimol_{dataset}_all_h_v1",
            "parameters": {
                "initialization": "scratch",
                "num_layers": 2,
                "embed_dim": 16,
                "ffn_embed_dim": 32,
                "num_heads": 4,
            },
        },
    }
    return {
        "experiment": {"name": "recipes", "output_dir": str(tmp_path), "seeds": [57]},
        "data": {
            "path": str(fixture),
            "target_columns": list(spec.target_columns),
            "split": "predefined",
            "split_column": "split",
        },
        "models": list(overrides),
        "model_overrides": overrides,
        "training": {"epochs": 2, "device": "cpu", "batch_size": 3},
        "task": {"loss": "mae"}
        if regression
        else {
            "type": spec.task_type,
            "loss": "bce_with_logits",
            "target_scaling": False,
        },
    }


@pytest.mark.parametrize("dataset", ["esol", "tox21"])
def test_optimizer_and_target_scaling_survive_selection(tmp_path, dataset):
    raw = _benchmark(tmp_path, dataset)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    result = run_benchmark(load_config(path), phase="tune")
    assert not result.failed, result.failed
    assert len(result.completed) == len(raw["models"])
    for directory in result.completed:
        model = directory.parent.name
        checkpoint = load_checkpoint(directory / "best.ckpt")
        manifest = json.loads(
            (directory / "run_manifest.json").read_text(encoding="utf8")
        )
        recipe = manifest["method"]["recipe"]
        params = checkpoint["optimizer_state_dict"]["param_groups"][0]
        assert recipe["optimization_task"]["target_scaling"] is (
            dataset == "esol" and model == "unimol"
        )
        assert recipe["task"]["loss"] == raw["task"]["loss"]
        if model == "unimol":
            assert recipe["optimizer"] == "molgnn.recipes.RawEpsilonAdamW"
            assert params["eps"] == 1e-6
            assert params["betas"] == (0.9, 0.99)
        if model == "molecular_graph_embedding" and dataset == "tox21":
            assert recipe["optimizer"] == "torch.optim.Adadelta"
            assert params["rho"] == 0.95
            assert params["eps"] == 1e-8
        if model == "molecular_graph_embedding" and dataset == "esol":
            assert recipe["optimizer"] == "molgnn.recipes.RawEpsilonAdamW"
            assert params["lr"] == 0.01
        if model == "trimnet_2020":
            assert recipe["optimizer"] == "torch.optim.Adam"
    evaluation = evaluate_locked(lock_selection(tmp_path / "recipes"))
    summary = json.loads(evaluation.summary_path.read_text(encoding="utf8"))
    assert summary["status"] == "completed"
    assert len({run["support_id"] for run in summary["runs"]}) == 1


def test_dry_run_requires_initializer_and_supported_width(tmp_path, capsys):
    raw = _benchmark(tmp_path, "tox21")
    path = tmp_path / "run.yaml"
    unimol = raw["model_overrides"]["unimol"]
    unimol["parameters"] = {}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    command = ["benchmark", "--dry-run", "--config", str(path)]
    assert main(command) == 2
    assert "requires pretrained_checkpoint" in capsys.readouterr().err
    raw["data"]["target_columns"] = raw["data"]["target_columns"][:2]
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(command) == 2
    assert "requires 12 targets, got 2" in capsys.readouterr().err
    assert not (tmp_path / "recipes").exists()
