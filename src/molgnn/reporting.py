"""Aggregate completed and failed runs without changing their denominator."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from .artifacts import AGGREGATE_METRICS_SCHEMA_VERSION
from .config import ResolvedConfig, TrainingConfig
from .provenance import read_json_object
from .run_contracts import RunnerError


def _summary_row(
    path: Path,
    seed: int,
    split_seed: int | None,
) -> dict[str, object]:
    test_history = path / "test_history.csv"
    manifest_path = path / "run_manifest.json"
    if manifest_path.exists() and read_json_object(manifest_path)["phase"] == "tune":
        return {
            "seed": seed,
            "split_seed": split_seed,
            "status": "completed",
            "epochs_completed": _completed_epoch_count(path),
            **read_json_object(path / "validation_result.json"),
        }
    with test_history.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RunnerError(f"test history is empty for seed {seed}")
    row = rows[-1]
    summary: dict[str, object] = {
        "seed": seed,
        "split_seed": split_seed,
        "status": "completed",
        "epochs_completed": _completed_epoch_count(path),
        "target_execution": "independent"
        if (path / "target_runs.json").exists()
        else "joint",
    }
    for key, value in row.items():
        if key in {"checkpoint_epoch", "sample_count"}:
            summary[key] = int(str(value))
        elif key not in {"epoch"} and value not in {None, ""}:
            try:
                summary[key] = float(str(value))
            except ValueError:
                summary[key] = value
    return summary


def _completed_epoch_count(path: Path) -> int | None:
    if (path / "target_runs.json").exists():
        return None
    run_results_path = path / "run_results.json"
    if not run_results_path.is_file():
        return None
    try:
        payload = json.loads(run_results_path.read_text(encoding="utf-8"))
        training = payload["training"]
        epochs = training["epochs"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RunnerError(
            f"could not read epoch history from '{run_results_path}'"
        ) from exc
    if not isinstance(epochs, list):
        raise RunnerError(f"epoch history must be a list in '{run_results_path}'")
    return len(epochs)


def _aggregate_metrics(
    seeds: tuple[int, ...],
    rows: Sequence[Mapping[str, object]],
    failed: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    completed = [row for row in rows if row.get("status") == "completed"]
    metadata = {
        "seed",
        "split_seed",
        "status",
        "epochs_completed",
        "checkpoint_epoch",
        "checkpoint_epochs",
        "sample_count",
        "target_execution",
    }
    runs = []
    for row in completed:
        run_metrics = {
            key: float(value)
            for key, value in row.items()
            if key not in metadata
            and isinstance(value, (int, float))
            and math.isfinite(value)
        }
        runs.append(
            {
                "seed": row["seed"],
                "split_seed": row.get("split_seed"),
                "epochs_completed": row.get("epochs_completed"),
                "checkpoint_epoch": row.get("checkpoint_epoch"),
                "checkpoint_epochs": row.get("checkpoint_epochs"),
                "sample_count": row.get("sample_count"),
                "metrics": run_metrics,
            }
        )
    metrics: dict[str, object] = {}
    for name in sorted({key for run in runs for key in run["metrics"]}):
        values_by_run = [
            {
                "seed": run["seed"],
                "split_seed": run["split_seed"],
                "value": run["metrics"][name],
            }
            for run in runs
            if name in run["metrics"]
        ]
        values = [float(item["value"]) for item in values_by_run]
        mean = sum(values) / len(values)
        std = None
        if len(values) >= 2:
            variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
            std = math.sqrt(variance)
        metrics[name] = {
            "count": len(values),
            "mean": mean,
            "std": std,
            "min": min(values),
            "max": max(values),
            "values_by_run": values_by_run,
        }
    is_complete = len(completed) == len(seeds) and not failed
    return {
        "status": "completed" if is_complete else "partial",
        "configured_run_count": len(seeds),
        "completed_run_count": len(completed),
        "failed_run_count": len(failed),
        "configured_seeds": list(seeds),
        "completed_seeds": [row["seed"] for row in completed],
        "runs": runs,
        "metrics": metrics,
        "failures": list(failed),
    }


def _aggregate_experiment_metrics(
    config: ResolvedConfig,
    model_names: tuple[str, ...],
    model_rows: Mapping[str, Sequence[Mapping[str, object]]],
    failures: Sequence[Mapping[str, object]],
    model_training: Mapping[str, TrainingConfig],
    *,
    configured_seeds: tuple[int, ...] | None = None,
    evaluated_split: str = "test",
) -> dict[str, object]:
    """Build one paper-style aggregate over independent model/seed runs."""
    seeds = configured_seeds or config.experiment.seeds
    models: dict[str, object] = {}
    for model_name in model_names:
        model_failures = [item for item in failures if item.get("model") == model_name]
        training = model_training[model_name]
        models[model_name] = {
            "training_epochs_configured": training.epochs,
            "checkpoint_selection": {
                "artifact": "target_runs.json"
                if any(
                    row.get("target_execution") == "independent"
                    for row in model_rows.get(model_name, ())
                )
                else "best.ckpt",
                "monitor": training.monitor,
                "mode": training.monitor_mode,
            },
            **_aggregate_metrics(
                seeds,
                model_rows.get(model_name, ()),
                model_failures,
            ),
        }
    is_complete = all(
        isinstance(model, Mapping) and model.get("status") == "completed"
        for model in models.values()
    )
    return {
        "schema_version": AGGREGATE_METRICS_SCHEMA_VERSION,
        "artifact_type": "evaluation_aggregate",
        "status": "completed" if is_complete else "partial",
        "protocol": {
            "aggregation_unit": "training_seed_with_recorded_partition",
            "epoch_values_aggregated": False,
            "evaluated_split": evaluated_split,
            "split_method": config.data.split,
            "split_seed_mode": config.data.split_seed_mode,
            "task_type": config.task.type,
            "target_columns": list(config.data.target_columns),
            "standard_deviation": {
                "type": "sample",
                "ddof": 1,
                "minimum_run_count": 2,
                "value_when_undefined": None,
            },
        },
        "configured_models": list(model_names),
        "configured_seeds": list(seeds),
        "models": models,
        "failures": list(failures),
    }
