"""Evaluate a frozen cohort without fitting or changing selected checkpoints."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from filelock import FileLock

from .artifacts import RunPaths, claim_experiment_directory, write_json_atomic
from .benchmark_comparison import paired_comparisons, test_support
from .checkpoint_evaluation import evaluate_checkpoint
from .config import config_from_snapshot
from .dataset import PreparedDataset, prepare_model_samples
from .models.registration import register_builtin_models
from .protocol import partition_manifest
from .provenance import (
    ProvenanceError,
    content_hash,
    file_hash,
    hardware_identity,
    read_json_object,
)
from .registry import get_model_spec
from .run_contracts import _SharedDatasetData
from .selection import artifact_path, verify_selection
from .splits import SplitIndices, validate_split_indices
from .target_bundle import is_target_bundle
from .target_evaluation import evaluate_target_bundle
from .transforms import register_builtin_transforms

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LockedEvaluationResult:
    summary_path: Path
    completed: int
    failed: int


def _frozen_split(
    root: Path, run: dict[str, object], release: dict[str, object]
) -> SplitIndices:
    directory = artifact_path(root, str(run["directory"]))
    rows = read_json_object(directory / "run_results.json")["split"]
    manifest = read_json_object(directory / "run_manifest.json")
    order = manifest["config"].get("split_order")
    partition = partition_manifest(release, rows, reject_overlap=True, order=order)
    if partition["partition_id"] != manifest["partition_id"]:
        raise ProvenanceError("Saved split no longer matches the run manifest")
    split = SplitIndices(
        **{
            name: tuple(order[name])
            if order
            else tuple(row["dataset_index"] for row in rows if row["split"] == name)
            for name in ("train", "validation", "test")
        }
    )
    validate_split_indices(split, len(release["records"]))
    return split


def _prepare_test_view(
    directory: Path, shared: _SharedDatasetData, indices: tuple[int, ...]
) -> PreparedDataset:
    from .run_preparation import _effective_graph_transform, _resolve_model_plan

    snapshot = read_json_object(directory / "run_manifest.json")["config"]
    config = config_from_snapshot(snapshot)
    plan = _resolve_model_plan(
        config, get_model_spec(config.model.name), shared.context
    )
    transform = _effective_graph_transform(plan, shared.dataset)
    return prepare_model_samples(shared.dataset, transform, indices=indices)


def _evaluate_run(
    root: Path,
    destination: Path,
    run: dict[str, object],
    shared: _SharedDatasetData,
    *,
    indices: tuple[int, ...],
    prepared: PreparedDataset,
) -> dict[str, object]:
    directory = artifact_path(root, str(run["directory"]))
    manifest = read_json_object(directory / "run_manifest.json")
    evaluation_start = time.perf_counter()
    if is_target_bundle(manifest):
        result, epochs = evaluate_target_bundle(
            directory, shared, indices, prepared=prepared
        )
        checkpoint_epoch = None
    else:
        result, checkpoint_epoch = evaluate_checkpoint(
            directory, shared, indices, prepared=prepared
        )
        epochs = None
    elapsed = time.perf_counter() - evaluation_start
    names = manifest["config"]["data"]["target_columns"]
    verified = test_support(result, shared, indices, names)
    paths = RunPaths.create(destination, str(run["model"]), int(run["seed"]))
    paths.write_test_predictions(result)
    paths.write_test_history(
        {"loss": result.loss, **result.metrics},
        checkpoint_epoch=checkpoint_epoch,
    )
    paths.mark_completed()
    return {
        "model": run["model"],
        "seed": run["seed"],
        "run_id": manifest["run_id"],
        "partition_id": manifest["partition_id"],
        "status": "completed",
        "loss": result.loss if math.isfinite(result.loss) else None,
        "metrics": {
            name: value if math.isfinite(value) else None
            for name, value in result.metrics.items()
        },
        "restore_evaluate_seconds": elapsed,
        "profile_id": manifest["method"]["profile_id"],
        **verified,
        "sample_count": result.sample_count,
        "valid_target_count": result.valid_target_count,
        "target_order": manifest["config"]["data"]["target_columns"],
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_epochs": epochs,
        "output_directory": paths.seed_dir.relative_to(root / "evaluation").as_posix(),
        "predictions_sha256": file_hash(paths.test_predictions_csv),
    }


def _restore_results(destination: Path, lock: dict) -> list[dict]:
    summary = read_json_object(destination / "evaluation.json")
    if summary.get("lock_id") != lock["lock_id"]:
        raise ProvenanceError("Evaluation belongs to a different selection lock")
    if summary.get("status") not in {"running", "interrupted"}:
        raise ProvenanceError("Cannot resume a finalized evaluation")
    rows = summary["runs"]
    if len(rows) != len(lock["runs"]) or summary.get("results_sha256") != content_hash(
        rows
    ):
        raise ProvenanceError("Evaluation results changed before resume")
    for index, (run, row) in enumerate(zip(lock["runs"], rows, strict=True)):
        receipt = destination / "receipts" / f"{index:06d}.json"
        if receipt.exists():
            saved = read_json_object(receipt)
            if row["status"] != "pending" and saved != row:
                raise ProvenanceError(
                    "Evaluation receipt differs from recorded results"
                )
            row = rows[index] = saved
        elif row["status"] != "pending":
            raise ProvenanceError("Missing evaluation receipt")
        if any(row.get(key) != run[key] for key in ("model", "seed", "run_id")):
            raise ProvenanceError("Evaluation differs from the locked cohort")
        if row["status"] == "completed":
            directory = artifact_path(destination, row["output_directory"])
            if (
                file_hash(directory / "test_predictions.csv")
                != row["predictions_sha256"]
            ):
                raise ProvenanceError(
                    "Completed test predictions changed before resume"
                )
        elif row["status"] not in {"failed", "pending"}:
            raise ProvenanceError("Unknown evaluation status")
    return rows


def evaluate_locked(
    selection_path: str | Path, *, resume: bool = False
) -> LockedEvaluationResult:
    from .run_preparation import _prepare_shared_dataset, _prepare_shared_geometry

    root, lock = verify_selection(selection_path)
    register_builtin_models()
    register_builtin_transforms()
    plan = read_json_object(root / "benchmark_plan.json")
    runs = lock["runs"]
    first = artifact_path(root, str(runs[0]["directory"]))
    config = config_from_snapshot(
        read_json_object(first / "run_manifest.json")["config"]
    )
    if plan.get("hardware") and plan["hardware"] != hardware_identity(
        config.training.device
    ):
        raise ProvenanceError("Evaluation hardware differs from the frozen tuning plan")
    shared = _prepare_shared_dataset(config, phase="tune")
    if shared.release != plan["dataset"]:
        raise ProvenanceError("Dataset content/cohort changed since tuning")
    specs = tuple(
        replace(
            get_model_spec(name),
            geometry_requirement=plan["methods"][name]["geometry_requirement"],
        )
        for name in plan["models"]
    )
    shared = _prepare_shared_geometry(shared, specs)
    if plan.get("geometry") != shared.metadata.get("geometry"):
        raise ProvenanceError("Frozen geometry differs from the test geometry")
    test_indices = {}
    for run in runs:
        directory = artifact_path(root, str(run["directory"]))
        snapshot = read_json_object(directory / "run_manifest.json")["config"]
        if snapshot.get("geometry") != shared.metadata.get("geometry"):
            raise ProvenanceError("Geometry changed since tuning")
        test_indices[run["run_id"]] = _frozen_split(root, run, shared.release).test
    with FileLock(root / ".evaluation.lock", timeout=0):
        return _evaluate_cohort(
            root,
            lock,
            plan,
            shared,
            test_indices,
            resume=resume,
        )


def _evaluate_cohort(
    root: Path,
    lock: dict,
    plan: dict,
    shared: _SharedDatasetData,
    test_indices: dict[str, tuple[int, ...]],
    *,
    resume: bool,
) -> LockedEvaluationResult:
    device = plan["config"]["training"]["device"]
    runs = lock["runs"]
    if resume:
        destination = artifact_path(root, "evaluation")
        results = _restore_results(destination, lock)
        sessions = destination / "attempts"
        output = sessions / f"{len(list(sessions.glob('[0-9]*'))) + 1:04d}"
        output.mkdir(parents=True, exist_ok=False)
    else:
        destination = output = claim_experiment_directory(root, "evaluation")
        results = [{**run, "status": "pending"} for run in runs]
    _write_evaluation_summary(destination, str(lock["lock_id"]), results, "running")
    cached_key = None
    prepared = None
    for index, run in enumerate(runs):
        if results[index]["status"] != "pending":
            continue
        try:
            indices = test_indices[run["run_id"]]
            settings = plan["methods"][run["model"]]
            key = (settings["representation_id"], indices)
            prepare_seconds = 0.0
            if key != cached_key or prepared is None:
                prepared = None
                start = time.perf_counter()
                directory = artifact_path(root, str(run["directory"]))
                prepared = _prepare_test_view(directory, shared, indices)
                cached_key = key
                prepare_seconds = time.perf_counter() - start
            result = _evaluate_run(
                root, output, run, shared, indices=indices, prepared=prepared
            )
            result["prepare_seconds"] = prepare_seconds
            result["restore_prepare_evaluate_seconds"] = (
                result["restore_evaluate_seconds"] + prepare_seconds
            )
            results[index] = result
        except Exception as exc:
            logger.exception("Locked evaluation failed for %s", run["directory"])
            results[index] = {
                **run,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:500],
            }
        except KeyboardInterrupt:
            _write_evaluation_summary(
                destination, str(lock["lock_id"]), results, "interrupted"
            )
            raise
        finally:
            if torch.cuda.is_available() and device in {"cuda", "auto"}:
                torch.cuda.empty_cache()
        write_json_atomic(
            destination / "receipts" / f"{index:06d}.json", results[index]
        )
        _write_evaluation_summary(destination, str(lock["lock_id"]), results, "running")
    failed = sum(result["status"] == "failed" for result in results)
    summary_path = _write_evaluation_summary(
        destination,
        str(lock["lock_id"]),
        results,
        "completed" if failed == 0 else "partial",
        comparisons=paired_comparisons(results, plan),
    )
    return LockedEvaluationResult(summary_path, len(runs) - failed, failed)


def _write_evaluation_summary(
    destination: Path,
    lock_id: str,
    results: list[dict[str, object]],
    status: str,
    *,
    comparisons: dict | None = None,
) -> Path:
    summary = {
        "schema_version": 1,
        "lock_id": lock_id,
        "status": status,
        "planned_run_count": len(results),
        "completed_run_count": sum(
            result["status"] == "completed" for result in results
        ),
        "failed_run_count": sum(result["status"] == "failed" for result in results),
        "pending_run_count": sum(result["status"] == "pending" for result in results),
        "runs": results,
        "results_sha256": content_hash(results),
    }
    if comparisons is not None:
        summary["comparisons"] = comparisons
    summary_path = write_json_atomic(destination / "evaluation.json", summary)
    write_json_atomic(
        destination / "status.json",
        {"status": status, "lock_id": lock_id},
    )
    return summary_path
