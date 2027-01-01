"""Training-only factor fitting, checkpoint provenance and validation-based schedule changes."""

import json

import pytest
import torch
import yaml

from molgnn.checkpointing import CheckpointError, load_checkpoint, restore_model
from molgnn.config import TrainingConfig, load_config
from molgnn.locked_evaluation import evaluate_locked
from molgnn.models.ewaldmp_2023.ocp import OCPPaiNNEwald
from molgnn.models.gemnet_2021.profiles import GEMNET_Q_PROFILE, GEMNET_T_PROFILE
from molgnn.models.gemnet_2021.source_model import SourceGemNetT
from molgnn.provenance import content_hash
from molgnn.recipes import build_optimizer, build_scheduler
from molgnn.runner import run_benchmark
from molgnn.selection import lock_selection

_SMALL = {
    "num_spherical": 3,
    "num_radial": 3,
    "num_blocks": 2,
    "emb_size_atom": 12,
    "emb_size_edge": 12,
    "emb_size_rbf": 4,
    "emb_size_cbf": 4,
    "emb_size_sbf": 6,
    "emb_size_trip": 6,
    "emb_size_quad": 4,
    "emb_size_bil_trip": 8,
    "emb_size_bil_quad": 6,
}


def test_calibration_only_sees_training_examples(tmp_path, monkeypatch):
    fixture = tmp_path / "mols.csv"
    fixture.write_text(
        "smiles,logS,split\nCCCO,1.,train\nCCCC,2.,train\nCCCN,3.,train\nCCO,2.,validation\n"
        "CCN,4.,validation\nc1ccccc1,5.,test\nC=O,1.,test\n",
        encoding="utf8",
    )
    overrides = {
        "ewaldmp": {
            "profile": "ewaldmp_ocp_train_v1",
            "parameters": {
                "hidden_channels": 12,
                "num_layers": 2,
                "num_k_rbf": 12,
                "num_rbf": 12,
            },
        },
        "gemnet_t": {"profile": GEMNET_T_PROFILE.name, "parameters": _SMALL},
        "gemnet_q": {"profile": GEMNET_Q_PROFILE.name, "parameters": _SMALL},
    }
    seen = []
    original = OCPPaiNNEwald.calibrate

    def calibrate(model, training, batch_size):
        seen.append({graph.smiles for graph in training})
        return original(model, training, batch_size)

    monkeypatch.setattr(OCPPaiNNEwald, "calibrate", calibrate)
    config = tmp_path / "study.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "experiment": {
                    "name": "calibrated",
                    "output_dir": str(tmp_path),
                    "seeds": [84],
                },
                "data": {
                    "path": str(fixture),
                    "target_columns": ["logS"],
                    "split": "predefined",
                    "split_column": "split",
                },
                "models": list(overrides),
                "model_overrides": overrides,
                "training": {"epochs": 2, "batch_size": 2, "device": "cpu"},
                "task": {"loss": "mae"},
            }
        ),
        encoding="utf8",
    )
    result = run_benchmark(load_config(config), phase="tune")
    assert not result.failed, result.failed
    assert len(result.completed) == 3
    for directory in result.completed:
        name = directory.parent.name
        resources = json.loads(
            (directory / "training_resources.json").read_text(encoding="utf8")
        )
        run = json.loads((directory / "run_manifest.json").read_text(encoding="utf8"))
        record = resources["calibration"]
        assert record["sample_count"] == 3
        assert run["method"]["calibration_policy"] == record["policy"]
        assert record["training_indices_sha256"] == content_hash(
            run["config"]["training_indices"]
        )
        assert (
            len(record["factors"])
            == {"ewaldmp": 2, "gemnet_t": 9, "gemnet_q": 15}[name]
        )
        for file in ("last.ckpt", "best.ckpt"):
            checkpoint = load_checkpoint(directory / file)
            assert checkpoint["calibration"] == record
            assert checkpoint["online_state_dict"]
        if name == "ewaldmp":
            model = OCPPaiNNEwald(1, **overrides[name]["parameters"])
            restore_model(model, checkpoint)
            checkpoint["model_state_dict"]["scales.0.value"] *= 2
            with pytest.raises(CheckpointError, match="calibration"):
                restore_model(model, checkpoint)
        else:
            assert checkpoint["scheduler_state_dict"]["updates"] == 2 * (
                checkpoint["epoch"] + 1
            )
    evaluated = evaluate_locked(lock_selection(tmp_path / "calibrated"))
    assert (
        json.loads(evaluated.summary_path.read_text(encoding="utf8"))["status"]
        == "completed"
    )
    assert seen == [{"CCCC", "CCCO", "CCCN"}]


def test_shared_parameter_gradients_and_two_schedule_clocks():
    model = SourceGemNetT(1, **_SMALL)
    recipe = TrainingConfig(
        **GEMNET_T_PROFILE.training,
        monitor="val_loss",
        monitor_mode="min",
        device="cpu",
        num_workers=0,
    )
    optimizer = build_optimizer(model, recipe)
    scheduler = build_scheduler(optimizer, recipe, steps_per_epoch=8)
    parameters = {id(value): name for name, value in model.named_parameters()}
    for group in optimizer.param_groups:
        for value in group["params"]:
            assert (group["weight_decay"] == 0.0) == (
                parameters[id(value)] in model.no_weight_decay()
            )
            value.grad = torch.ones_like(value)
    model.scale_shared_grads()
    assert torch.all(model.mlp_cbf3.weight.grad == 0.5)
    assert torch.all(model.mlp_rbf_out.weight.grad == 1 / 3)
    assert torch.all(model.atom_emb.weight.grad == 1.0)
    for step in range(9):
        rate = 0.001 * (step + 1) / 3750 * 0.01 ** (step / 4500000)
        expected = rate if step < 8 else rate * 0.5
        assert optimizer.param_groups[0]["lr"] == pytest.approx(
            expected, rel=1e-9, abs=1e-15
        )
        optimizer.step()
        scheduler.after_update()
        scheduler.step(10.0)
    assert scheduler.cooldown_counter == 3
