"""One shared optimization/checkpoint lifecycle for every neural method."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader as PyGDataLoader

from .checkpointing import restore_model, save_checkpoint_atomic
from .config import to_serializable_dict
from .dataset import TrainingLoaders, build_dataloaders
from .evaluator import evaluate
from .methods import fit_method_objective, optimization_task, resolve_method_manifest
from .objectives import LEGACY_OBJECTIVE, TrainingObjective
from .provenance import content_hash, file_hash, read_json_object, write_json_once
from .recipes import build_optimizer, build_scheduler, optimizer_name
from .registry import build_model, validate_required_batch_fields
from .run_contracts import RunExecution, RunnerError
from .target_evaluation import evaluate_target_bundle
from .target_views import independent_targets, project_run, training_indices
from .tasks import TaskAdapter, build_task_adapter
from .trainer import EpochRecord, FitResult, StrategyResult, fit, resolve_device


def _write_run_metadata(
    run: RunExecution, objective_metadata: dict[str, object]
) -> dict[str, object]:
    config, shared = run.config, run.shared
    snapshot = to_serializable_dict(config)
    snapshot.update(shared.metadata)
    snapshot["resolved_split_seed"] = run.seed_split.split_seed
    snapshot["split_order"] = run.seed_split.partition.get("order")
    snapshot["training_indices"] = (
        None
        if independent_targets(run.model_spec, run.config.num_targets)
        else list(training_indices(run))
    )
    if run.training_strategy is not None:
        objective_metadata = {"id": "UNKNOWN_EXTERNAL_STRATEGY"}
    snapshot["training_objective"] = objective_metadata
    snapshot["optimization_task"] = optimization_task(run.model_spec, config)
    method = resolve_method_manifest(
        run.model_spec,
        run.resolved_run.parameters,
        shared.context.feature_schema_version,
        {
            "training": snapshot["training"],
            "task": snapshot["task"],
            "optimization_task": snapshot["optimization_task"],
            "optimizer": optimizer_name(config.training.optimizer)
            if run.training_strategy is None
            else "UNKNOWN_EXTERNAL_STRATEGY",
            "scheduler": config.training.scheduler
            if run.training_strategy is None
            else "UNKNOWN_EXTERNAL_STRATEGY",
        },
        objective_metadata=objective_metadata,
    )
    manifest = {
        "schema_version": 1,
        "phase": shared.metadata["phase"],
        "method": method,
        "runtime": shared.metadata["runtime"],
        "dataset_release_id": shared.release["release_id"],
        "partition_id": run.seed_split.partition["partition_id"],
        "training_seed": run.resolved_run.seed,
        "config": snapshot,
        "target_support": run.seed_split.target_support,
        "identity_overlap": run.seed_split.partition["identity_overlap"],
    }
    write_json_once(
        run.paths.seed_dir / "run_manifest.json",
        {"run_id": content_hash(manifest), **manifest},
    )
    root_config = to_serializable_dict(
        replace(
            config,
            experiment=replace(config.experiment, seed=config.experiment.seeds[0]),
        )
    )
    root_config.update(shared.metadata)
    run.paths.write_experiment_config(root_config)
    run.paths.write_config(snapshot)
    run.paths.write_split_rows(run.seed_split.split_records)
    return snapshot


def _run_model_seed(run: RunExecution, *, defer_test: bool = False) -> Path:
    try:
        run.paths.mark_running()
        independent = independent_targets(run.model_spec, run.config.num_targets)
        if independent:
            _train_independent_targets(run)
        else:
            _fit_and_evaluate(run, defer_test=defer_test)
        run.paths.mark_completed()
        if not independent:
            print(f"run: {run.paths.seed_dir}")
        return run.paths.seed_dir
    except Exception as exc:
        run.paths.mark_failed(exc)
        raise


def _fit_and_evaluate(run: RunExecution, *, defer_test: bool) -> None:
    _seed_everything(run.resolved_run.seed)
    objective = fit_method_objective(run.model_spec, run.seed_split.target_support)
    if (
        run.training_strategy is not None
        and objective.metadata()["id"] != LEGACY_OBJECTIVE.name
    ):
        raise RunnerError(
            "External training strategies cannot replace a method-owned objective"
        )
    snapshot = _write_run_metadata(run, objective.metadata())
    model, adapter, result = _train_run(run, snapshot, objective)
    if run.shared.metadata["phase"] == "exploratory" and not defer_test:
        _evaluate_exploratory(run, model, adapter, result)
    else:
        record = result.history[result.best_epoch]
        write_json_once(
            run.paths.seed_dir / "validation_result.json",
            {
                "checkpoint_epoch": result.best_epoch + 1,
                "monitor": result.best_value,
                "loss": record.val_loss,
                "sample_count": len(run.seed_split.splits.validation),
                **{
                    name.removeprefix("val_"): value if math.isfinite(value) else None
                    for name, value in record.metrics.items()
                    if name.startswith("val_") and name != "val_loss"
                },
            },
        )


def _train_independent_targets(run: RunExecution) -> None:
    if run.training_strategy is not None:
        raise RunnerError(
            "Independent targets require the registered training lifecycle"
        )
    _write_run_metadata(
        run,
        {
            "id": "independent_target_objectives_v1",
            "fit_scope": "per_target_train",
            "child_objective_id": run.model_spec.selected_profile.objective.name,
        },
    )
    targets = []
    for index, name in enumerate(run.config.data.target_columns):
        child = project_run(run, index)
        directory = _run_model_seed(child, defer_test=True)
        manifest = read_json_object(directory / "run_manifest.json")
        targets.append(
            {
                "target_index": index,
                "target": name,
                "directory": directory.relative_to(run.paths.seed_dir).as_posix(),
                "run_id": manifest["run_id"],
                "checkpoint_sha256": file_hash(directory / "best.ckpt"),
            }
        )
    payload = {
        "schema_version": 1,
        "seed_policy": "reset_shared_training_seed_per_target",
        "targets": targets,
    }
    write_json_once(
        run.paths.seed_dir / "target_runs.json",
        {"bundle_id": content_hash(payload), **payload},
    )
    _evaluate_selected_targets(run)


def _evaluate_selected_targets(run: RunExecution) -> None:
    validation, epochs = evaluate_target_bundle(
        run.paths.seed_dir,
        run.shared,
        run.seed_split.splits.validation,
        prepared=run.prepared,
    )
    monitor = run.config.training.monitor.removeprefix("val_")
    value = validation.loss if monitor == "loss" else validation.metrics[monitor]
    if not math.isfinite(value):
        raise RunnerError(
            f"Undefined validation monitor for the target bundle: {monitor}"
        )
    write_json_once(
        run.paths.seed_dir / "validation_result.json",
        {
            "checkpoint_epoch": None,
            "checkpoint_epochs": epochs,
            "target_execution": "independent",
            "monitor": value,
            "loss": validation.loss,
            "sample_count": validation.sample_count,
            **{
                name: metric if math.isfinite(metric) else None
                for name, metric in validation.metrics.items()
            },
        },
    )
    if run.shared.metadata["phase"] == "exploratory":
        test, _ = evaluate_target_bundle(
            run.paths.seed_dir,
            run.shared,
            run.seed_split.splits.test,
            prepared=run.prepared,
        )
        run.paths.write_test_history(
            {"loss": test.loss, **test.metrics}, sample_count=test.sample_count
        )
        run.paths.write_test_predictions(test)


def _train_run(
    run: RunExecution, snapshot: dict[str, object], objective: TrainingObjective
) -> tuple[torch.nn.Module, TaskAdapter, FitResult]:
    training = run.resolved_run.training
    loaders = build_dataloaders(
        run.prepared,
        run.seed_split.splits,
        training.batch_size,
        run.resolved_run.seed,
        training.num_workers,
        include_test=False,
        shuffle=training.shuffle,
        drop_last=training.drop_last,
        min_batch_fraction=training.min_batch_fraction,
        train_indices=tuple(snapshot["training_indices"]),
    )
    validate_required_batch_fields(next(iter(loaders.train_eval)), run.model_spec)
    model = build_model(run.model_spec, run.resolved_run.parameters, run.shared.context)
    adapter = build_task_adapter(
        run.config.task,
        run.seed_split.scaler,
        training_target_scaling=snapshot["optimization_task"]["target_scaling"],
    )
    print(f"model: {run.model_spec.name} seed: {run.resolved_run.seed}")
    epoch_started = time.perf_counter()

    def on_epoch(record: EpochRecord) -> None:
        nonlocal epoch_started
        now = time.perf_counter()
        run.paths.append_epoch_history(
            record,
            learning_rate=record.metrics.get("learning_rate", training.learning_rate),
            epoch_seconds=now - epoch_started,
        )
        epoch_started = now
        print(
            f"epoch {record.epoch_number}: train={record.train_eval_loss:.6g} "
            f"val={record.val_loss:.6g} monitor={record.monitor:.6g} "
            f"best={'yes' if record.is_best else 'no'}"
        )

    accelerator = resolve_device(training.device)
    if accelerator.type == "cuda":
        torch.cuda.reset_peak_memory_stats(accelerator)
    fit_start = time.perf_counter()
    strategy = _fit_with_strategy(run, model, loaders, adapter, on_epoch, objective)
    result = strategy.fit_result
    updates = [row.metrics.get("train_optimizer_steps") for row in result.history]
    record = getattr(model, "calibration_record", None)
    calibration = None if record is None else record(model.state_dict(), snapshot)
    write_json_once(
        run.paths.seed_dir / "training_resources.json",
        {
            "calibration": calibration,
            "device": str(accelerator),
            "optimizer_steps": sum(updates) if None not in updates else None,
            "selected_optimizer_step": sum(updates[: result.best_epoch + 1])
            if None not in updates
            else None,
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "trainable_parameter_count": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
            "fit_and_validation_seconds": time.perf_counter() - fit_start,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(accelerator)
            if accelerator.type == "cuda"
            else None,
        },
    )
    print(f"best epoch: {result.best_epoch + 1} monitor={result.best_value:.6g}")
    _save_checkpoints(run, model, strategy, snapshot, calibration)
    restore_model(
        model,
        run.paths.best_checkpoint,
        expected_feature_schema_version=run.shared.context.feature_schema_version,
    )
    return model, adapter, result


def _save_checkpoints(
    run: RunExecution,
    model: torch.nn.Module,
    strategy: StrategyResult,
    snapshot: dict[str, object],
    calibration: dict[str, object] | None,
) -> None:
    result = strategy.fit_result
    scaler = None if run.seed_split.scaler is None else run.seed_split.scaler.to_dict()
    common = {
        "monitor_name": run.resolved_run.training.monitor,
        "resolved_config": snapshot,
        "feature_schema_version": run.shared.context.feature_schema_version,
        "target_scaler_state": scaler,
        "calibration": calibration,
    }
    save_checkpoint_atomic(
        run.paths.best_checkpoint,
        epoch=result.best_epoch,
        monitor_value=result.best_value,
        model_state_dict=result.best_state_dict,
        online_state_dict=result.best_online_state_dict,
        optimizer_state_dict=result.best_optimizer_state_dict
        or strategy.optimizer_state_dict,
        scheduler_state_dict=result.best_scheduler_state_dict,
        **common,
    )
    last = result.history[-1]
    save_checkpoint_atomic(
        run.paths.last_checkpoint,
        epoch=last.epoch,
        monitor_value=last.monitor
        if math.isfinite(last.monitor)
        else result.best_value,
        model_state_dict=result.last_averaged_state_dict or model.state_dict(),
        online_state_dict=model.state_dict()
        if result.last_averaged_state_dict is not None
        else None,
        optimizer_state_dict=strategy.optimizer_state_dict,
        scheduler_state_dict=strategy.scheduler_state_dict,
        rng_state=_rng_state(),
        **common,
    )


def _evaluate_exploratory(
    run: RunExecution,
    model: torch.nn.Module,
    adapter: TaskAdapter,
    fit_result: FitResult,
) -> None:
    loader = PyGDataLoader(
        [run.prepared[index] for index in run.seed_split.splits.test],
        batch_size=run.resolved_run.training.batch_size,
        shuffle=False,
    )
    result = evaluate(
        model,
        loader,
        adapter,
        fit_result.device,
        return_predictions=True,
        target_names=run.config.data.target_columns,
    )
    run.paths.write_test_history(
        {"epoch": fit_result.best_epoch + 1, "loss": result.loss, **result.metrics},
        checkpoint_epoch=fit_result.best_epoch + 1,
        sample_count=result.sample_count,
    )
    run.paths.write_test_predictions(result)


def _fit_with_strategy(
    run: RunExecution,
    model: torch.nn.Module,
    loaders: TrainingLoaders,
    adapter: TaskAdapter,
    on_epoch: Callable[[EpochRecord], None],
    objective: TrainingObjective,
) -> StrategyResult:
    training = run.resolved_run.training
    device = resolve_device(training.device)
    print(f"device: {device}")
    strategy = run.training_strategy
    if strategy is None:
        optimization = optimization_task(run.model_spec, run.config)
        training_adapter = adapter
        if optimization["type"] == "regression":
            training_adapter = replace(adapter, loss_name=optimization["loss"])
        optimizer = build_optimizer(model, training)
        scheduler = build_scheduler(
            optimizer,
            training,
            len(loaders.train),
            num_training_samples=len(loaders.train.dataset),
        )
        return StrategyResult(
            fit_result=fit(
                model,
                loaders,
                optimizer,
                adapter,
                epochs=training.epochs,
                patience=training.patience,
                minimum_epochs=training.minimum_epochs,
                monitor=training.monitor,
                monitor_mode=training.monitor_mode,
                device=device,
                scheduler=scheduler,
                objective=objective,
                training_adapter=training_adapter,
                max_grad_norm=training.max_grad_norm,
                grad_norm_scope=training.grad_norm_scope,
                max_steps=training.max_steps,
                ema_decay=training.ema_decay,
                ema_warmup=training.ema_warmup,
                target_names=run.config.data.target_columns,
                callbacks=(on_epoch,),
            ),
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=None if scheduler is None else scheduler.state_dict(),
        )
    try:
        result = strategy.callback(
            model,
            loaders,
            adapter,
            training,
            device=device,
            target_names=run.config.data.target_columns,
            on_epoch=on_epoch,
        )
    except Exception as exc:
        raise RunnerError(
            f"Training strategy '{strategy.reference}' failed: {exc}"
        ) from exc
    if not isinstance(result, StrategyResult):
        raise RunnerError(
            f"Training strategy '{strategy.reference}' must return molgnn.trainer.StrategyResult"
        )
    return result


def _rng_state() -> dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None,
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
