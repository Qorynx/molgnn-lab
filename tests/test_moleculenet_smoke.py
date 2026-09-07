"""MoleculeNet smoke-matrix planning and minimal training integration."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from molgnn.geometry import ensure_sample_geometry
from molgnn.models.registration import register_builtin_models
from molgnn.moleculenet_smoke import (
    MOLECULENET_DATASETS,
    SMOKE_MODEL_PARAMETERS,
    build_smoke_config,
    featurize_moleculenet_smoke,
    ordered_smoke_models,
    run_moleculenet_smoke,
    write_moleculenet_fixture,
)
from molgnn.registry import available_models, get_model_spec
from molgnn.runner import _effective_graph_transform
from molgnn.transforms import get_graph_transform, register_builtin_transforms


def test_catalog_matches_pyg_moleculenet_task_widths_and_all_model_profiles() -> None:
    assert tuple(spec.name for spec in MOLECULENET_DATASETS) == (
        "esol",
        "freesolv",
        "lipo",
        "pcba",
        "muv",
        "hiv",
        "bace",
        "bbbp",
        "tox21",
        "toxcast",
        "sider",
        "clintox",
    )
    assert {spec.name: spec.num_targets for spec in MOLECULENET_DATASETS} == {
        "esol": 1,
        "freesolv": 1,
        "lipo": 1,
        "pcba": 128,
        "muv": 17,
        "hiv": 1,
        "bace": 1,
        "bbbp": 1,
        "tox21": 12,
        "toxcast": 617,
        "sider": 27,
        "clintox": 2,
    }

    register_builtin_models()
    builtin_names = {
        name
        for name in available_models()
        if get_model_spec(name).factory.__module__.startswith("molgnn.models.")
    }
    assert set(SMOKE_MODEL_PARAMETERS) == builtin_names
    assert set(ordered_smoke_models()) == builtin_names


def test_fixture_and_featurizer_preserve_multitask_masks_before_geometry(
    tmp_path: Path,
) -> None:
    toxcast = next(spec for spec in MOLECULENET_DATASETS if spec.name == "toxcast")
    fixture = write_moleculenet_fixture(toxcast, tmp_path / "toxcast.csv")
    with fixture.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    assert len(rows) == 9
    assert len(toxcast.target_columns) == 617
    assert rows[1]["target_000"] == ""
    assert [row["split"] for row in rows].count("train") == 5
    assert [row["split"] for row in rows].count("validation") == 2
    assert [row["split"] for row in rows].count("test") == 2

    sample = featurize_moleculenet_smoke(
        "CCO",
        targets=[0.0, 1.0],
        target_mask=[True, False],
        sample_id=3,
    )
    assert getattr(sample, "pos", None) is None
    enriched, record = ensure_sample_geometry(sample)
    assert enriched.pos.shape == (sample.x.shape[0], 3)
    assert enriched.atomic_number.shape == (sample.x.shape[0],)
    assert record.source == "etkdg_v3"
    assert sample.y_mask.tolist() == [[True, False]]


def test_geometry_prerequisites_do_not_suppress_model_transform() -> None:
    register_builtin_models()
    register_builtin_transforms()
    sample = featurize_moleculenet_smoke(
        "CCO", targets=[0.0], target_mask=[True], sample_id=0
    )
    sample, _ = ensure_sample_geometry(sample)
    spec = get_model_spec("schnet")
    transform = get_graph_transform(spec.graph_transform_name)
    plan = SimpleNamespace(spec=spec, graph_transform=transform)

    assert _effective_graph_transform(plan, [sample]) is transform


def test_build_config_selects_every_requested_model_in_order(tmp_path: Path) -> None:
    esol = MOLECULENET_DATASETS[0]
    models = ("dimenet", "gcn_baseline")
    fixture = write_moleculenet_fixture(esol, tmp_path / "esol.csv")
    config = build_smoke_config(
        esol,
        fixture_path=fixture,
        output_dir=tmp_path,
        model_names=models,
        epochs=1,
        device="cpu",
        seed=7,
    )

    assert config.models == models
    assert config.experiment.seeds == (7,)
    assert config.training.epochs == 1
    assert config.data.split == "predefined"
    assert config.num_targets == 1


def test_one_dataset_model_pair_produces_training_artifacts(tmp_path: Path) -> None:
    result = run_moleculenet_smoke(
        tmp_path,
        dataset_names=("esol",),
        model_names=("dimenet",),
        epochs=1,
        device="cpu",
        seed=5,
    )

    assert result.passed == 1
    assert result.failed == 0
    assert result.report_path.is_file()
    assert result.summary_path.is_file()
    run_dir = Path(result.entries[0].run_dir)
    assert (run_dir / "best.ckpt").is_file()
    assert (run_dir / "run_results.json").is_file()
    assert (run_dir / "test_predictions.csv").is_file()
    config = (run_dir / "config.yaml").read_text(encoding="utf-8")
    assert "generator: ETKDGv3" in config
    assert "seed: 23630" in config


@pytest.mark.skipif(
    os.environ.get("MOLGNN_RUN_FULL_MOLECULENET_SMOKE") != "1",
    reason="set MOLGNN_RUN_FULL_MOLECULENET_SMOKE=1 for the full matrix",
)
def test_full_moleculenet_all_model_training_matrix(tmp_path: Path) -> None:
    result = run_moleculenet_smoke(tmp_path, epochs=1, device="cpu", seed=17)

    assert len(result.entries) == len(MOLECULENET_DATASETS) * len(
        ordered_smoke_models()
    )
    assert result.failed == 0
