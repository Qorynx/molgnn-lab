"""Freeze a complete development cohort before granting final test access."""

from __future__ import annotations

import re
from pathlib import Path

from .provenance import (
    ProvenanceError,
    content_hash,
    file_hash,
    read_json_object,
    runtime_identity,
    write_json_once,
)
from .target_bundle import is_target_bundle, target_entries

_RUN_FILES = (
    "run_manifest.json",
    "config.yaml",
    "run_results.json",
    "validation_result.json",
    "status.json",
)


def artifact_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ProvenanceError(f"Artifact escapes benchmark root: {relative}")
    return path


def _planned_runs(
    plan: dict[str, object], aggregate: dict[str, object]
) -> list[dict[str, object]]:
    payload = {key: value for key, value in plan.items() if key != "plan_id"}
    if plan.get("plan_id") != content_hash(payload):
        raise ProvenanceError("Benchmark plan changed since it was frozen")
    models, seeds = plan.get("models"), plan.get("seeds")
    if (
        not isinstance(models, list)
        or not models
        or not isinstance(seeds, list)
        or not seeds
    ):
        raise ProvenanceError("Benchmark plan must contain models and seeds")
    planned = {
        (model, seed): {
            "model": model,
            "seed": seed,
            "directory": f"{model}/seed_{seed:03d}",
        }
        for model in models
        for seed in seeds
    }
    if "attempts" not in aggregate:
        if plan.get("attempt_schema"):
            raise ProvenanceError("Tuning attempt history is missing")
        return list(planned.values())
    completed = {}
    for attempt in aggregate["attempts"]:
        key = (attempt["model"], attempt["seed"])
        if (
            key not in planned
            or key in completed
            or attempt["plan_id"] != plan["plan_id"]
        ):
            raise ProvenanceError("Attempt history differs from the frozen cohort")
        relative = attempt["directory"]
        suffix = planned[key]["directory"]
        if not re.fullmatch(r"(?:attempts/[0-9]{4}/)?" + re.escape(suffix), relative):
            raise ProvenanceError("Invalid tuning attempt directory")
        if attempt["status"] == "completed":
            completed[key] = {
                **planned[key],
                "directory": relative,
                "files_sha256": attempt["files_sha256"],
            }
        elif attempt["status"] != "interrupted":
            raise ProvenanceError("Cannot lock failed attempts")
    if planned.keys() != completed.keys():
        raise ProvenanceError("Incomplete tuning attempt history")
    return [completed[key] for key in planned]


def _check_method(plan: dict[str, object], manifest: dict[str, object]) -> None:
    if "methods" not in plan:
        return
    method = manifest["method"]
    recipe = method["recipe"]
    snapshot = manifest["config"]
    settings = plan["methods"].get(method["architecture_id"])
    if not settings or any(
        (
            method["profile_id"] != settings["profile_id"],
            method["geometry_requirement"] != settings["geometry_requirement"],
            method["graph_transform"] != settings["graph_transform"],
            method.get("batch_dependent", False)
            != settings.get("batch_dependent", False),
            method.get("target_execution", "joint")
            != settings.get("target_execution", "joint"),
            method["parameters"] != settings["parameters"],
            "initialization" in settings
            and method["initialization"] != settings["initialization"],
            recipe["training"] != settings["training"],
            recipe["task"] != settings["evaluation_task"],
            recipe["optimization_task"] != settings["optimization_task"],
            snapshot["model"]["parameters"] != settings["parameters"],
            snapshot["model"]["profile"] != settings["profile_id"],
            snapshot["training"] != settings["training"],
            snapshot["task"] != settings["evaluation_task"],
            snapshot["optimization_task"] != settings["optimization_task"],
        )
    ):
        raise ProvenanceError("Run settings differ from the frozen method recipe")


def _validate_run(
    root: Path, run: dict[str, object], plan: dict[str, object]
) -> dict[str, object]:
    directory = artifact_path(root, str(run["directory"]))
    manifest = read_json_object(directory / "run_manifest.json")
    payload = {key: value for key, value in manifest.items() if key != "run_id"}
    if manifest.get("run_id") != content_hash(payload):
        raise ProvenanceError(f"Run manifest identity mismatch: {directory}")
    test_outputs = ("test_history.csv", "test_predictions.csv")
    if manifest.get("phase") != "tune" or any(
        (directory / name).exists() for name in test_outputs
    ):
        raise ProvenanceError(f"Only untested tuning runs can be locked: {directory}")
    if read_json_object(directory / "status.json").get("status") != "completed":
        raise ProvenanceError(f"Run has not completed: {directory}")
    method = manifest["method"]
    if manifest["config"].get("benchmark_plan_id") != plan["plan_id"]:
        raise ProvenanceError("Run belongs to a different benchmark plan")
    _check_method(plan, manifest)
    if (
        method["architecture_id"] != run["model"]
        or manifest["training_seed"] != run["seed"]
    ):
        raise ProvenanceError(
            f"Run does not match the planned method/seed: {directory}"
        )
    partition = plan["partitions"][str(run["seed"])]
    if manifest["config"].get("split_order") != partition.get("order"):
        raise ProvenanceError("Run has different evaluation order from the frozen plan")
    if manifest["config"].get("geometry") != plan.get("geometry"):
        raise ProvenanceError("Run has different geometry from the frozen plan")
    if manifest["partition_id"] != partition["partition_id"]:
        raise ProvenanceError(f"Run does not match the planned partition: {directory}")
    if (
        manifest["runtime"] != plan["runtime"]
        or manifest["dataset_release_id"] != plan["dataset"]["release_id"]
    ):
        raise ProvenanceError(
            f"Run provenance differs from the benchmark plan: {directory}"
        )
    if is_target_bundle(manifest):
        for entry in target_entries(directory, manifest):
            _validate_run(
                root,
                {**run, "directory": f"{run['directory']}/{entry['directory']}"},
                plan,
            )
    return {**run, "run_id": manifest["run_id"]}


def _run_files(root: Path, run: dict[str, object]) -> list[str]:
    directory = artifact_path(root, str(run["directory"]))
    manifest = read_json_object(directory / "run_manifest.json")
    names = [f"{run['directory']}/{filename}" for filename in _RUN_FILES]
    if is_target_bundle(manifest):
        names.append(f"{run['directory']}/target_runs.json")
        for entry in target_entries(directory, manifest):
            names.extend(
                _run_files(
                    root,
                    {**run, "directory": f"{run['directory']}/{entry['directory']}"},
                )
            )
    else:
        names.append(f"{run['directory']}/best.ckpt")
        names.append(f"{run['directory']}/training_resources.json")
    return names


def run_file_hashes(root: Path, run: dict[str, object]) -> dict[str, str]:
    return {
        path: file_hash(artifact_path(root, path)) for path in _run_files(root, run)
    }


def lock_selection(benchmark_root: str | Path) -> Path:
    root = Path(benchmark_root).expanduser().resolve()
    plan = read_json_object(root / "benchmark_plan.json")
    if plan.get("phase") != "tune":
        raise ProvenanceError(
            "Only a tune campaign can be locked; exploratory results already accessed test"
        )
    if plan["runtime"] != runtime_identity():
        raise ProvenanceError(
            "Code or environment changed since tuning; selection was not locked"
        )
    aggregate = read_json_object(root / "aggregate_metrics.json")
    if aggregate.get("status") != "completed" or aggregate.get("failures"):
        raise ProvenanceError(
            "The entire planned cohort must complete before selection is locked"
        )
    runs = [_validate_run(root, run, plan) for run in _planned_runs(plan, aggregate)]
    # The selected checkpoints are self-contained. Verify the source weights once at lock time.
    for settings in plan["methods"].values():
        initialization = settings["initialization"]
        if "requested_checkpoint" in initialization:
            checkpoint = Path(initialization["requested_checkpoint"])
            if file_hash(checkpoint) != initialization["requested_checkpoint_sha256"]:
                raise ProvenanceError(
                    f"Initialization checkpoint changed: {checkpoint}"
                )
    files = {
        name: file_hash(root / name)
        for name in ("benchmark_plan.json", "aggregate_metrics.json")
    }
    for run in runs:
        artifacts = run_file_hashes(root, run)
        if "files_sha256" in run and content_hash(artifacts) != run["files_sha256"]:
            raise ProvenanceError(
                f"Completed tuning artifacts changed: {run['directory']}"
            )
        files.update(artifacts)
    payload = {
        "schema_version": 1,
        "runtime": plan["runtime"],
        "runs": runs,
        "files": files,
    }
    return write_json_once(
        root / "selection.lock.json", {"lock_id": content_hash(payload), **payload}
    )


def verify_selection(selection_path: str | Path) -> tuple[Path, dict[str, object]]:
    path = Path(selection_path).expanduser().resolve()
    root = path.parent
    lock = read_json_object(path)
    payload = {key: value for key, value in lock.items() if key != "lock_id"}
    if lock.get("schema_version") != 1 or lock.get("lock_id") != content_hash(payload):
        raise ProvenanceError("Selection lock identity/schema mismatch")
    if lock["runtime"] != runtime_identity():
        raise ProvenanceError("Code or environment changed since selection was locked")
    files = lock.get("files")
    if not isinstance(files, dict) or not files:
        raise ProvenanceError("Selection lock has no artifact hashes")
    for relative, expected_hash in files.items():
        if file_hash(artifact_path(root, relative)) != expected_hash:
            raise ProvenanceError(f"Locked artifact changed: {relative}")
    plan = read_json_object(root / "benchmark_plan.json")
    aggregate = read_json_object(root / "aggregate_metrics.json")
    expected_runs = [
        _validate_run(root, run, plan) for run in _planned_runs(plan, aggregate)
    ]
    if lock["runs"] != expected_runs:
        raise ProvenanceError("Selection no longer covers the entire planned cohort")
    return root, lock
