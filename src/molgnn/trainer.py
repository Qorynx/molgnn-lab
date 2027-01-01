"""Model-agnostic training, early stopping, and fit-loop primitives."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .dataset import TrainingLoaders
from .evaluator import EvaluationResult, evaluate
from .models.base import ModelTrainingOutput
from .objectives import (
    MeanTaskObjective,
    ObjectiveAccumulator,
    ObjectiveError,
    TrainingObjective,
)
from .recipes import EpochSchedule, ExponentialPlateau, StagedPlateau, WarmupPlateau
from .tasks import RegressionTaskAdapter, TaskAdapter, TaskError, transform_targets


class TrainerError(RuntimeError):
    """Raised when a training step or fit monitor is invalid."""


@dataclass(frozen=True)
class TrainEpochResult:
    """Weighted optimization loss and batch counters for one epoch."""

    optimization_loss: float
    valid_target_count: int
    skipped_empty_target_batches: int
    batch_count: int
    objective_terms: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def optimizer_steps(self) -> int:
        return self.batch_count - self.skipped_empty_target_batches

    @property
    def loss(self) -> float:
        """Short alias for ``optimization_loss``."""
        return self.optimization_loss


@dataclass(frozen=True)
class EpochRecord:
    """One zero-based fit-loop epoch record."""

    epoch: int
    train_optimization_loss: float
    train_eval_loss: float
    val_loss: float
    metrics: dict[str, float]
    monitor: float
    is_best: bool
    skipped_empty_target_batches: int
    objective_terms: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def epoch_number(self) -> int:
        """One-based epoch number for human-facing artifacts."""
        return self.epoch + 1


@dataclass(frozen=True)
class FitResult:
    """Fit history and the best in-memory model state."""

    history: tuple[EpochRecord, ...]
    best_epoch: int
    best_value: float
    stopped_early: bool
    best_state_dict: dict[str, Tensor]
    device: torch.device
    best_optimizer_state_dict: Mapping[str, object] | None = None
    best_scheduler_state_dict: Mapping[str, object] | None = None
    best_online_state_dict: dict[str, Tensor] | None = None
    last_averaged_state_dict: dict[str, Tensor] | None = None


@dataclass(frozen=True)
class StrategyResult:
    """Normalized result returned by an optional external training strategy."""

    fit_result: FitResult
    optimizer_state_dict: Mapping[str, object]
    scheduler_state_dict: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.fit_result, FitResult):
            raise TrainerError("strategy result must contain a FitResult")
        if not isinstance(self.optimizer_state_dict, Mapping):
            raise TrainerError("strategy optimizer_state_dict must be a mapping")
        if not self.fit_result.history:
            raise TrainerError("strategy fit result must include at least one epoch")
        if not 0 <= self.fit_result.best_epoch < len(self.fit_result.history):
            raise TrainerError("strategy best_epoch must index its fit history")


@dataclass
class EarlyStoppingState:
    """Strict-improvement early stopping state for min/max monitors."""

    mode: Literal["min", "max"]
    patience: int | None
    min_delta: float = 0.0
    best_value: float | None = None
    best_epoch: int | None = None
    bad_epochs: int = 0
    stopped: bool = False
    seen_finite: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"min", "max"}:
            raise TrainerError("early stopping mode must be min or max")
        if self.patience is not None and (
            isinstance(self.patience, bool)
            or not isinstance(self.patience, int)
            or self.patience < 1
        ):
            raise TrainerError("early stopping patience must be a positive integer")
        if self.min_delta < 0 or not math.isfinite(self.min_delta):
            raise TrainerError(
                "early stopping min_delta must be finite and non-negative"
            )

    def update(self, value: float, epoch: int) -> bool:
        """Record a monitor value and return whether it strictly improved."""
        if not math.isfinite(value):
            self.bad_epochs += 1
            self.stopped = (
                self.patience is not None and self.bad_epochs >= self.patience
            )
            return False
        self.seen_finite = True
        improved = self.best_value is None or (
            value < self.best_value - self.min_delta
            if self.mode == "min"
            else value > self.best_value + self.min_delta
        )
        if improved:
            self.best_value = value
            self.best_epoch = epoch
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        self.stopped = self.patience is not None and self.bad_epochs >= self.patience
        return improved


def resolve_device(requested: str | torch.device) -> torch.device:
    """Resolve cpu/cuda/auto without silently falling back from requested CUDA."""
    value = str(requested).lower() if isinstance(requested, str) else str(requested)
    if value == "cpu":
        return torch.device("cpu")
    if value == "cuda":
        if not torch.cuda.is_available():
            raise TrainerError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise TrainerError("device must be cpu, cuda, or auto")


def _clip_gradients(model: nn.Module, limit: float, scope: str) -> None:
    if scope == "parameter":
        for parameter in model.parameters():
            if parameter.grad is not None:
                nn.utils.clip_grad_norm_(parameter, limit, error_if_nonfinite=True)
    elif scope == "global":
        nn.utils.clip_grad_norm_(model.parameters(), limit, error_if_nonfinite=True)
    else:
        raise TrainerError(f"Unknown gradient norm scope {scope!r}")


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[object],
    optimizer: Optimizer,
    task_adapter: TaskAdapter,
    device: torch.device | str,
    *,
    epoch: int = 0,
    scheduler: LRScheduler | None = None,
    objective: TrainingObjective | None = None,
    max_grad_norm: float | None = None,
    grad_norm_scope: str = "global",
    max_steps: int | None = None,
    average: AveragedModel | None = None,
) -> TrainEpochResult:
    """Run one optimization epoch with valid-target weighted loss."""
    if not isinstance(model, nn.Module):
        raise TrainerError("model must be a torch.nn.Module")
    training_device = torch.device(device)
    model.train()
    objective = MeanTaskObjective() if objective is None else objective
    accumulator = ObjectiveAccumulator()
    project_parameters = getattr(model, "project_parameters", None)
    scale_grads = getattr(model, "scale_shared_grads", None)
    valid_target_count = 0
    skipped_empty_target_batches = 0
    batch_count = 0

    for batch_index, batch in enumerate(loader):
        batch_count += 1
        optimizer.zero_grad(set_to_none=True)
        batch_to = getattr(batch, "to", None)
        if not callable(batch_to):
            raise TrainerError(f"batch {batch_index} does not support .to(device)")
        device_batch = batch_to(training_device)
        targets = getattr(device_batch, "y", None)
        mask = getattr(device_batch, "y_mask", None)
        if not isinstance(targets, Tensor) or not isinstance(mask, Tensor):
            raise TrainerError(f"batch {batch_index} is missing y/y_mask tensors")
        training_forward = getattr(model, "forward_training", None)
        output = (
            training_forward(device_batch)
            if callable(training_forward)
            else ModelTrainingOutput(model(device_batch))
        )
        if not isinstance(output, ModelTrainingOutput):
            raise TrainerError(
                f"model training output at epoch {epoch}, batch {batch_index} "
                "must be a ModelTrainingOutput"
            )
        predictions = (output.prediction, *output.auxiliary_predictions)
        if any(not isinstance(prediction, Tensor) for prediction in predictions):
            raise TrainerError(
                f"model predictions at epoch {epoch}, batch {batch_index} must be tensors"
            )
        try:
            result = objective(output, targets, mask, task_adapter)
        except (TaskError, ObjectiveError) as exc:
            raise TrainerError(
                f"invalid task batch at epoch {epoch}, batch {batch_index}: {exc}"
            ) from exc
        target_count = int(mask.sum().item())
        if result is None:
            skipped_empty_target_batches += 1
            continue
        loss = result.loss
        if not torch.isfinite(loss).item():
            raise TrainerError(f"non-finite loss at epoch {epoch}, batch {batch_index}")
        loss.backward()
        if callable(scale_grads):
            scale_grads()
        _validate_gradients(model, epoch=epoch, batch_index=batch_index)
        if max_grad_norm is not None:
            _clip_gradients(model, max_grad_norm, grad_norm_scope)
        if isinstance(scheduler, WarmupPlateau):
            scheduler.before_update()
        optimizer.step()
        if callable(project_parameters):
            project_parameters()
        if average is not None:
            average.update_parameters(model)
        if isinstance(scheduler, (ExponentialPlateau, StagedPlateau)):
            scheduler.after_update()
        elif scheduler is not None and not isinstance(
            scheduler, (ReduceLROnPlateau, EpochSchedule)
        ):
            scheduler.step()
        accumulator.add(result)
        valid_target_count += target_count
        if (
            max_steps is not None
            and batch_count - skipped_empty_target_batches >= max_steps
        ):
            break

    return TrainEpochResult(
        optimization_loss=accumulator.loss,
        valid_target_count=valid_target_count,
        skipped_empty_target_batches=skipped_empty_target_batches,
        batch_count=batch_count,
        objective_terms=accumulator.totals,
    )


def _fit_training_statistics(
    model: nn.Module, loaders: TrainingLoaders, adapter: TaskAdapter
) -> None:
    initialize = getattr(model, "fit_training_statistics", None)
    if not callable(initialize):
        return
    scaler = adapter.scaler if isinstance(adapter, RegressionTaskAdapter) else None
    initialize(
        (
            sample,
            sample.y
            if scaler is None
            else transform_targets(sample.y, scaler, sample.y_mask),
        )
        for sample in loaders.train.dataset
    )


def _snapshot_weights(model: nn.Module) -> dict[str, Tensor]:
    return {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }


def _ema_model(model: nn.Module, decay: float, warmup: bool) -> AveragedModel:
    def update(averaged, current, count):
        rate = decay
        if warmup:
            # The initial copy counts as one, so count equals the current optimizer step.
            step = int(count)
            rate = min(decay, (1 + step) / (10 + step))
        get_ema_multi_avg_fn(rate)(averaged, current, count)

    average = AveragedModel(model, multi_avg_fn=update)
    average.update_parameters(model)
    return average


def fit(
    model: nn.Module,
    loaders: TrainingLoaders,
    optimizer: Optimizer,
    task_adapter: TaskAdapter,
    *,
    epochs: int,
    patience: int | None,
    monitor: str = "val_loss",
    monitor_mode: Literal["min", "max"] = "min",
    device: str | torch.device = "auto",
    target_names: Sequence[str] | None = None,
    callbacks: Sequence[Callable[[EpochRecord], None]] = (),
    scheduler: LRScheduler | None = None,
    objective: TrainingObjective | None = None,
    training_adapter: TaskAdapter | None = None,
    max_grad_norm: float | None = None,
    grad_norm_scope: str = "global",
    max_steps: int | None = None,
    ema_decay: float | None = None,
    ema_warmup: bool = False,
    minimum_epochs: int = 0,
) -> FitResult:
    """Fit using only train/train-eval/validation loaders and early stopping."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise TrainerError("epochs must be a positive integer")
    resolved_device = resolve_device(device)
    effective_adapter = task_adapter if training_adapter is None else training_adapter
    _fit_training_statistics(model, loaders, effective_adapter)
    model.to(resolved_device)
    calibrate = getattr(model, "calibrate", None)
    if callable(calibrate):
        calibrate(loaders.train.dataset, loaders.train.batch_size)
    average = None
    evaluation_model = model
    if ema_decay is not None:
        average = _ema_model(model, ema_decay, ema_warmup)
        evaluation_model = average.module
    best_online_state = None
    stopping = EarlyStoppingState(mode=monitor_mode, patience=patience)
    history: list[EpochRecord] = []
    best_state_dict: dict[str, Tensor] | None = None
    best_optimizer_state = None
    best_scheduler_state = None
    callback_values = (callbacks,) if callable(callbacks) else tuple(callbacks)

    remaining_steps = max_steps
    for epoch in range(epochs):
        train_result = train_one_epoch(
            model,
            loaders.train,
            optimizer,
            effective_adapter,
            resolved_device,
            epoch=epoch,
            scheduler=scheduler,
            objective=objective,
            max_grad_norm=max_grad_norm,
            grad_norm_scope=grad_norm_scope,
            max_steps=remaining_steps,
            average=average,
        )
        if train_result.optimizer_steps == 0:
            raise TrainerError(
                f"No optimizer updates in epoch {epoch + 1}. Check training masks and batch policy"
            )
        if remaining_steps is not None:
            remaining_steps -= train_result.optimizer_steps
        train_eval = evaluate(
            evaluation_model,
            loaders.train_eval,
            task_adapter,
            resolved_device,
            target_names=target_names,
        )
        validation = evaluate(
            evaluation_model,
            loaders.validation,
            task_adapter,
            resolved_device,
            target_names=target_names,
        )
        metrics = _epoch_metrics(train_result, train_eval, validation)
        metrics["learning_rate"] = optimizer.param_groups[0]["lr"]
        monitor_value = _monitor_value(monitor, metrics)
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(metrics["val_loss"])
        elif isinstance(scheduler, EpochSchedule):
            scheduler.step()
        is_best = stopping.update(monitor_value, epoch)
        if is_best:
            best_state_dict = _snapshot_weights(evaluation_model)
            if average is not None:
                best_online_state = _snapshot_weights(model)
            best_optimizer_state = _optimizer_snapshot(optimizer)
            best_scheduler_state = (
                None if scheduler is None else copy.deepcopy(scheduler.state_dict())
            )
        record = EpochRecord(
            epoch=epoch,
            train_optimization_loss=train_result.optimization_loss,
            train_eval_loss=train_eval.loss,
            val_loss=validation.loss,
            metrics=metrics,
            monitor=monitor_value,
            is_best=is_best,
            skipped_empty_target_batches=train_result.skipped_empty_target_batches,
            objective_terms=train_result.objective_terms,
        )
        history.append(record)
        for callback in callback_values:
            callback(record)
        if (stopping.stopped and epoch + 1 >= minimum_epochs) or remaining_steps == 0:
            break

    if (
        not stopping.seen_finite
        or stopping.best_value is None
        or stopping.best_epoch is None
    ):
        raise TrainerError(f"monitor '{monitor}' had no finite value during fit")
    if best_state_dict is None:
        raise TrainerError("fit completed without a best model state")
    return FitResult(
        history=tuple(history),
        best_epoch=stopping.best_epoch,
        best_value=stopping.best_value,
        stopped_early=stopping.stopped and len(history) >= minimum_epochs,
        best_state_dict=best_state_dict,
        device=resolved_device,
        best_optimizer_state_dict=best_optimizer_state,
        best_scheduler_state_dict=best_scheduler_state,
        best_online_state_dict=best_online_state,
        last_averaged_state_dict=_snapshot_weights(evaluation_model)
        if average is not None
        else None,
    )


def _optimizer_snapshot(optimizer: Optimizer) -> dict[str, object]:
    """Keep the selected Adam moments off the accelerator alongside its weights."""
    state = optimizer.state_dict()
    return {
        "param_groups": copy.deepcopy(state["param_groups"]),
        "state": {
            parameter_id: {
                name: value.detach().cpu().clone()
                if isinstance(value, Tensor)
                else copy.deepcopy(value)
                for name, value in values.items()
            }
            for parameter_id, values in state["state"].items()
        },
    }


def _validate_gradients(model: nn.Module, *, epoch: int, batch_index: int) -> None:
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise TrainerError(
                f"non-finite gradient at epoch {epoch}, batch {batch_index}, parameter '{name}'"
            )


def _epoch_metrics(
    train_result: TrainEpochResult,
    train_eval: EvaluationResult,
    validation: EvaluationResult,
) -> dict[str, float]:
    metrics = {
        "loss": train_result.optimization_loss,
        "train_optimization_loss": train_result.optimization_loss,
        "train_optimizer_steps": train_result.optimizer_steps,
        "train_skipped_empty_target_batches": train_result.skipped_empty_target_batches,
        "train_loss": train_eval.loss,
        "val_loss": validation.loss,
    }
    metrics.update(
        {f"train_{name}": value for name, value in train_eval.metrics.items()}
    )
    metrics.update({f"val_{name}": value for name, value in validation.metrics.items()})
    metrics.update(validation.metrics)
    return metrics


def _monitor_value(monitor: str, metrics: dict[str, float]) -> float:
    if monitor not in metrics:
        raise TrainerError(f"unsupported fit monitor '{monitor}'")
    return metrics[monitor]


__all__ = [
    "EarlyStoppingState",
    "EpochRecord",
    "FitResult",
    "StrategyResult",
    "TrainEpochResult",
    "TrainerError",
    "fit",
    "resolve_device",
    "train_one_epoch",
]
