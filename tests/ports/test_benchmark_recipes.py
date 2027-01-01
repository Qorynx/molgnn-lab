"""Regression checks for shared selection and method-specific training policy."""

import json

import pytest
import yaml

from molgnn.cli import main
from molgnn.config import load_config
from molgnn.runner import RunnerError, run_benchmark


def test_dry_run_resolves_presets_and_partial_schedule(tmp_path, capsys):
    path = tmp_path / "test.yaml"
    base = tmp_path / "base.yaml"
    base.write_text("training: {epochs: 2, device: cpu}\n", encoding="utf8")
    raw = {
        "extends": base.name,
        "models": ["dmpnn", "attentivefp"],
        "task": {"loss": "mae"},
        "model_overrides": {
            "dmpnn": {
                "profile": "chemprop_2_2_3_v2",
                "training": {"scheduler_parameters": {"warmup_epochs": 0}},
            },
            "attentivefp": {"profile": "attentivefp_legacy_lipo"},
        },
    }
    path.write_text(yaml.safe_dump(raw), encoding="utf8")
    assert main(["benchmark", "--dry-run", "--config", str(path)]) == 0
    methods = json.loads(capsys.readouterr().out)["methods"]
    attentive = methods["attentivefp"]
    chemprop = methods["dmpnn"]
    assert attentive["training"]["learning_rate"] == 10**-2.5
    assert attentive["optimization_task"]["target_scaling"] is False
    assert chemprop["optimization_task"]["target_scaling"] is True
    assert (
        chemprop["optimization_task"]["loss"]
        == attentive["optimization_task"]["loss"]
        == "mse"
    )
    assert chemprop["evaluation_task"] == attentive["evaluation_task"]
    assert chemprop["evaluation_task"]["loss"] == "mae"
    assert chemprop["training"]["scheduler_parameters"] == {
        "warmup_epochs": 0,
        "max_lr": 0.001,
        "final_lr": 0.0001,
    }
    raw["model_overrides"]["dmpnn"]["training"] = {"scheduler": "none"}
    raw["training"] = {"learning_rate_overrides": {"readout.": 1e-4}}
    base.write_text("task: {target_scaling: true}\n", encoding="utf8")
    path.write_text(yaml.safe_dump(raw), encoding="utf8")
    assert main(["benchmark", "--dry-run", "--config", str(path)]) == 0
    methods = json.loads(capsys.readouterr().out)["methods"]
    assert methods["dmpnn"]["training"]["scheduler_parameters"] == {}
    assert "training.learning_rate_overrides" in methods["dmpnn"]["source_deviations"]
    assert "task.target_scaling" in methods["attentivefp"]["source_deviations"]


@pytest.mark.parametrize(
    "change", [{"monitor": "loss"}, {"monitor": "val_rmse"}, {"monitor_mode": "max"}]
)
def test_tuning_requires_same_validation_rule(tmp_path, change):
    path = tmp_path / "test.yaml"
    raw = {
        "models": ["dmpnn", "attentivefp"],
        "data": {"split_seed": 3},
        "model_overrides": {"attentivefp": {"training": change}},
    }
    path.write_text(yaml.safe_dump(raw), encoding="utf8")
    with pytest.raises(RunnerError, match="validation monitor"):
        run_benchmark(load_config(path), phase="tune")


@pytest.mark.parametrize(
    "metric, wrong_mode", [("val_r2", "min"), ("mae", "max"), ("val_loss", "max")]
)
def test_tuning_rejects_reversed_selection(tmp_path, capsys, metric, wrong_mode):
    path = tmp_path / "selection.yaml"
    raw = {
        "models": ["dmpnn"],
        "data": {"split_seed": 3},
        "training": {"monitor": metric, "monitor_mode": wrong_mode},
    }
    path.write_text(yaml.safe_dump(raw), encoding="utf8")
    assert main(["tune", "--config", str(path), "--dry-run"]) == 2
    assert "monitor_mode" in capsys.readouterr().err


def test_dry_run_checks_qm9_contract_without_constructing_dataset(tmp_path, capsys):
    path = tmp_path / "native.yaml"
    raw = {
        "models": ["dmpnn"],
        "data": {"source": "qm9", "target_columns": ["gap"], "split_seed": 42},
        "task": {
            "type": "binary_classification",
            "loss": "bce_with_logits",
            "target_scaling": False,
            "metrics": ["roc_auc"],
        },
    }
    path.write_text(yaml.safe_dump(raw), encoding="utf8")
    assert main(["tune", "--config", str(path), "--dry-run"]) == 2
    assert "regression tasks only" in capsys.readouterr().err
    del raw["task"]
    raw["data"]["target_columns"] = ["unavailable"]
    path.write_text(yaml.safe_dump(raw), encoding="utf8")
    assert main(["tune", "--config", str(path), "--dry-run"]) == 2
    assert "unknown QM9 target" in capsys.readouterr().err


@pytest.mark.parametrize("change", [{"device": "cuda"}, {"num_workers": 2}])
def test_tuning_requires_common_runtime(tmp_path, change):
    path = tmp_path / "runtime.yaml"
    raw = {
        "experiment": {"name": "runtime", "output_dir": str(tmp_path)},
        "models": ["dmpnn", "attentivefp"],
        "data": {"split_seed": 3},
        "training": {"device": "cpu"},
        "model_overrides": {"attentivefp": {"training": change}},
    }
    path.write_text(yaml.safe_dump(raw), encoding="utf8")
    with pytest.raises(RunnerError, match="shared device and num_workers"):
        run_benchmark(load_config(path), phase="tune")


def test_inconsistent_source_head_is_rejected_before_training(tmp_path, capsys):
    path = tmp_path / "test.yaml"
    path.write_text(
        "model: {name: attentivefp, profile: attentivefp_legacy_esol, "
        "parameters: {head_type: binary_two_logit}}",
        encoding="utf8",
    )
    assert main(["benchmark", "--config", str(path), "--dry-run"]) == 2
    assert "head_type" in capsys.readouterr().err


def test_frozen_nested_defaults_and_undeclared_keywords():
    from molgnn.methods import select_method_profile
    from molgnn.models.registration import register_builtin_models
    from molgnn.registry import (
        BuildContext,
        RegistryError,
        available_models,
        get_model_spec,
        resolve_model_parameters,
    )

    register_builtin_models()
    context = BuildContext(153, 14, 1)
    for name in available_models():
        spec = get_model_spec(name)
        for profile in spec.profiles:
            selected = select_method_profile(spec, profile.name)
            defaults = resolve_model_parameters(selected, {}, context)
            assert set(defaults) - set(profile.parameters) <= {"pretrained_checkpoint"}
    selected = select_method_profile(
        get_model_spec("transformer_m"), "transformer_m_qm9h_scratch_repair_v1"
    )
    profile = selected.selected_profile
    params = resolve_model_parameters(selected, {"mode_prob": [0.0, 0.0, 1.0]}, context)
    with pytest.raises(RegistryError, match="mode_prob"):
        resolve_model_parameters(selected, {"mode_prob": [0.2, 0.2, 0.6]}, context)
    task = {"type": "regression", **profile.tasks["regression"]}
    changes = profile.deviations({**params, "new_option": 10}, profile.training, task)
    assert changes["parameters.new_option"] == {"source": "UNKNOWN", "effective": 10}
    assert "parameters.mode_prob" not in changes
    assert "parameters.pretrained_checkpoint" not in changes
