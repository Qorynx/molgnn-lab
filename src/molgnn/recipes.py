"""Optimizer and schedule execution independent of model names."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.optim import Adadelta, Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler, ReduceLROnPlateau, StepLR

if TYPE_CHECKING:
    from .config import TrainingConfig


def _validate_plateau(options: Mapping[str, object]) -> None:
    if set(options) - {"threshold", "cooldown", "warmup_steps"} != {
        "factor",
        "patience",
        "min_lr",
    }:
        raise ValueError("ReduceLROnPlateau requires factor, patience and min_lr")
    factor, patience, minimum = (
        options["factor"],
        options["patience"],
        options["min_lr"],
    )
    if type(factor) not in (int, float) or not 0 < factor < 1:
        raise ValueError("ReduceLROnPlateau factor must be between zero and one")
    if type(patience) is not int or patience < 0:
        raise ValueError("ReduceLROnPlateau patience must be a non-negative integer")
    if type(minimum) not in (int, float) or not math.isfinite(minimum) or minimum < 0:
        raise ValueError("ReduceLROnPlateau min_lr must be finite and non-negative")
    warmup = options.get("warmup_steps", 0)
    if type(warmup) is not int or warmup < 0:
        raise ValueError(
            "ReduceLROnPlateau warmup_steps must be a non-negative integer"
        )
    threshold = options.get("threshold", 1e-4)
    cooldown = options.get("cooldown", 0)
    if (
        type(threshold) not in (int, float)
        or not math.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError("ReduceLROnPlateau threshold must be finite and non-negative")
    if type(cooldown) is not int or cooldown < 0:
        raise ValueError("ReduceLROnPlateau cooldown must be a non-negative integer")


def cosine_updates(optimizer: Optimizer, steps: int, warmup_steps: int = 0) -> LambdaLR:
    """CosineAnnealingLR with linear LR overrides before the first warmup_steps updates."""
    denominator = 1 + math.cos(math.pi * max(0, warmup_steps - 1) / steps)

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return (1 + math.cos(math.pi * min(step, steps) / steps)) / denominator

    return LambdaLR(optimizer, multiplier)


def exponential_updates(
    optimizer: Optimizer, *, decay_steps: int, decay_rate: float, warmup_steps: int
) -> LambdaLR:
    """A linear ramp starting at 1/warmup_steps multiplied by a continuous exponential."""

    def multiplier(step: int) -> float:
        ramp = 1.0
        if step < warmup_steps:
            start = 1.0 / warmup_steps
            ramp = start + (1 - start) * step / warmup_steps
        return ramp * decay_rate ** (step / decay_steps)

    return LambdaLR(optimizer, multiplier)


def _validate_exponential(parameters: dict[str, object]) -> None:
    if set(parameters) != {"decay_steps", "decay_rate", "warmup_steps"}:
        raise ValueError("Exponential requires decay_steps, decay_rate, warmup_steps")
    steps, rate, warmup = (
        parameters["decay_steps"],
        parameters["decay_rate"],
        parameters["warmup_steps"],
    )
    if type(steps) is not int or steps < 1 or type(warmup) is not int or warmup < 0:
        raise ValueError(
            "Exponential requires positive integer decay_steps and nonnegative integer warmup_steps"
        )
    if type(rate) not in (int, float) or not 0 < rate <= 1:
        raise ValueError("Exponential decay_rate must be in (0,1]")


def _fractional_exponential(
    optimizer: Optimizer,
    training: TrainingConfig,
    steps_per_epoch: int,
    samples: int | None,
) -> LambdaLR:
    """GradualWarmupScheduler.step(epoch + batch_index / (N / batch_size)) after each update."""
    if samples is None or samples <= 0 or steps_per_epoch < 1:
        raise ValueError(
            "Fractional epoch decay requires positive training sample and batch counts"
        )
    gamma = training.scheduler_parameters["gamma"]

    def multiplier(step: int) -> float:
        epoch, index = divmod(max(0, step - 1), steps_per_epoch)
        current = epoch + index * training.batch_size / samples
        if current <= 1.0:
            return current
        # The first call past warmup returns the last LR before handing off to ExponentialLR.
        if step == steps_per_epoch + 2:
            return 1.0
        return gamma ** (current - 1.0)

    return LambdaLR(optimizer, multiplier)


class WarmupPlateau(ReduceLROnPlateau):
    """Linear pre-update warmup and independent plateau checks after validation."""

    def __init__(self, optimizer: Optimizer, *, warmup_steps: int, **options):
        super().__init__(optimizer, mode="min", **options)
        self.peak_rates = [group["lr"] for group in optimizer.param_groups]
        self.warmup_steps = warmup_steps
        self.updates = 0

    def before_update(self) -> None:
        if self.updates < self.warmup_steps:
            fraction = (self.updates + 1) / self.warmup_steps
            for group, peak in zip(
                self.optimizer.param_groups, self.peak_rates, strict=True
            ):
                group["lr"] = fraction * peak
        self.updates += 1


class ExponentialPlateau(ReduceLROnPlateau):
    """Apply an update-based warmup and decay to peaks reduced on validation plateaus."""

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        warmup_steps: int,
        decay_steps: int,
        decay_rate: float,
        **options,
    ):
        super().__init__(optimizer, mode="min", **options)
        self.peak_rates = [group["lr"] for group in optimizer.param_groups]
        self.warmup_steps = max(1, warmup_steps)
        self.decay_steps = decay_steps
        self.decay_rate = decay_rate
        self.updates = 0
        self._set_rates()

    def _set_rates(self) -> None:
        ramp = min((self.updates + 1) / self.warmup_steps, 1.0)
        decay = self.decay_rate ** (self.updates / self.decay_steps)
        self._last_lr = [rate * ramp * decay for rate in self.peak_rates]
        for group, rate in zip(self.optimizer.param_groups, self._last_lr, strict=True):
            group["lr"] = rate

    def after_update(self) -> None:
        self.updates += 1
        self._set_rates()

    def _reduce_lr(self, epoch: int) -> None:
        self.peak_rates = [
            max(rate * self.factor, minimum)
            for rate, minimum in zip(self.peak_rates, self.min_lrs, strict=True)
        ]


class StagedPlateau(ReduceLROnPlateau):
    """Sequentially release parameter groups. Warmup advances on update and validation calls."""

    def __init__(self, optimizer: Optimizer, *, phases: tuple[int, ...], **options):
        super().__init__(optimizer, mode="min", **options)
        self.phases = tuple(phases)
        self.peak_rates = [group["lr"] for group in optimizer.param_groups]
        self.calls = 0
        self.total = sum(phases)
        for group in optimizer.param_groups:
            if not 0 <= group.get("warmup_phase", 0) < len(phases):
                raise ValueError("Optimizer group uses an undefined warmup phase")
            group["lr"] = 0.0
        self._last_lr = [0.0] * len(self.peak_rates)

    def after_update(self) -> None:
        if self.calls >= self.total:
            return
        index, offset = 0, self.calls
        while offset >= self.phases[index]:
            offset -= self.phases[index]
            index += 1
        ratio = (offset + 1) / self.phases[index]
        for group, peak in zip(
            self.optimizer.param_groups, self.peak_rates, strict=True
        ):
            if group.get("warmup_phase", 0) <= index:
                group["lr"] = peak * ratio
        self.calls += 1
        self._last_lr = [group["lr"] for group in self.optimizer.param_groups]

    def step(self, metrics: float, epoch: int | None = None) -> None:
        if self.calls < self.total:
            self.after_update()
        else:
            super().step(metrics, epoch)


class EpochSchedule(LambdaLR):
    """Advance once per completed epoch, including epochs with skipped labels."""


def _epoch_linear(optimizer: Optimizer, training: TrainingConfig) -> EpochSchedule:
    warmup = training.scheduler_parameters.get("warmup_epochs", 0)
    period = training.scheduler_parameters.get("period", training.epochs)

    def multiplier(epoch: int) -> float:
        if epoch < warmup:
            return epoch / warmup
        return max(0.0, (period - epoch) / (period - warmup))

    return EpochSchedule(optimizer, multiplier)


def _cosine_with_floor(optimizer: Optimizer, training: TrainingConfig) -> EpochSchedule:
    """Epoch-indexed cosine with a linear warmup included in the first cycle (timm)."""
    params = training.scheduler_parameters
    warmup = params["warmup_epochs"]
    initial = params["warmup_lr"]
    floor = params["min_lr"]

    def schedule(peak: float):
        def factor(epoch: int) -> float:
            if not peak:
                return 1.0
            if epoch < warmup:
                return (initial + epoch * (peak - initial) / warmup) / peak
            progress = min(1.0, epoch / training.epochs)
            return (
                floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * progress))
            ) / peak

        return factor

    return EpochSchedule(
        optimizer, [schedule(group["lr"]) for group in optimizer.param_groups]
    )


def _epoch_cosine(optimizer: Optimizer, training: TrainingConfig) -> EpochSchedule:
    options = training.scheduler_parameters
    interval = options.get("calls_per_epoch", 1)
    offset = options.get("initial_step", 0)
    period = options.get("period", training.epochs)
    warmup = options.get("warmup_epochs", 0)

    def multiplier(epoch: int) -> float:
        step = offset + epoch * interval
        if step < warmup:
            return max(1e-6, step / warmup)
        progress = (step - warmup) / max(1, period - warmup)
        return (1 + math.cos(math.pi * progress)) / 2

    return EpochSchedule(optimizer, multiplier)


def polynomial_updates(
    optimizer: Optimizer,
    *,
    steps: int,
    warmup_steps: int,
    end_lr: float,
    power: float = 1.0,
    initial_step: int = 0,
) -> LambdaLR:
    """Start at update zero, or at one when the source steps before its first optimizer call."""

    def group_multiplier(peak: float):
        def multiplier(step: int) -> float:
            step += initial_step
            if warmup_steps and step <= warmup_steps:
                return step / warmup_steps
            remaining = max(0.0, 1 - (step - warmup_steps) / (steps - warmup_steps))
            return ((peak - end_lr) * remaining**power + end_lr) / peak if peak else 1.0

        return multiplier

    return LambdaLR(
        optimizer, [group_multiplier(group["lr"]) for group in optimizer.param_groups]
    )


def _dataset_polynomial(
    optimizer: Optimizer, training: TrainingConfig, count: int | None
) -> LambdaLR:
    if count is None or count < 1:
        raise ValueError(
            "Dataset-relative polynomial schedules require the training sample count"
        )
    options = training.scheduler_parameters
    if "micro_batch_size" not in options:
        steps = max(1, training.epochs * count // training.batch_size)
        return polynomial_updates(
            optimizer,
            steps=steps,
            warmup_steps=int(steps * options["warmup_ratio"]),
            end_lr=options["end_lr"],
            initial_step=options["initial_step"],
        )
    micro = math.gcd(training.batch_size, options["micro_batch_size"])
    update_frequency = training.batch_size // micro
    batches = count // micro if training.drop_last else math.ceil(count / micro)
    # Uni-Core trainer.init_total_train_steps adds one before integer division.
    steps = max(1, (batches + 1) // update_frequency) * training.epochs
    warmup = int(steps * options["warmup_ratio"])
    return polynomial_updates(optimizer, steps=steps, warmup_steps=warmup, end_lr=0.0)


def _validate_polynomial(training: TrainingConfig) -> None:
    options = training.scheduler_parameters
    if "warmup_ratio" in options:
        ratio = options["warmup_ratio"]
        if type(ratio) not in (float, int) or not 0 < ratio < 1:
            raise ValueError("Expected warmup_ratio in (0, 1)")
        if set(options) == {"warmup_ratio", "micro_batch_size"}:
            if (
                type(options["micro_batch_size"]) is not int
                or options["micro_batch_size"] < 1
            ):
                raise ValueError("Expected a positive integer micro_batch_size")
            return
        if set(options) != {"warmup_ratio", "initial_step", "end_lr"}:
            raise ValueError(
                "Use micro_batch_size or the pair initial_step, end_lr with warmup_ratio"
            )
        if type(options["initial_step"]) is not int or options["initial_step"] not in (
            0,
            1,
        ):
            raise ValueError("Polynomial initial_step must be 0 or 1")
        if (
            type(options["end_lr"]) not in (int, float)
            or not 0 <= options["end_lr"] <= training.learning_rate
        ):
            raise ValueError("Polynomial end_lr must be between zero and learning_rate")
        return
    if set(options) - {"steps", "warmup_steps", "power", "end_lr"}:
        raise ValueError("Unexpected polynomial schedule parameter")
    steps = options.get("steps")
    warmup = options.get("warmup_steps")
    end = options.get("end_lr")
    power = options.get("power", 1.0)
    if type(steps) is not int or type(warmup) is not int or not 0 <= warmup < steps:
        raise ValueError(
            "Polynomial requires integer steps with 0 <= warmup_steps < steps"
        )
    if type(end) not in (int, float) or not 0 <= end <= training.learning_rate:
        raise ValueError("Polynomial end_lr must be between zero and learning_rate")
    if type(power) not in (int, float) or not math.isfinite(power) or power <= 0:
        raise ValueError("Polynomial power must be finite and positive")


def validate_schedule(training: TrainingConfig) -> None:
    parameters = training.scheduler_parameters
    if training.scheduler == "polynomial":
        _validate_polynomial(training)
        return
    if training.scheduler == "epoch_linear":
        if set(parameters) - {"warmup_epochs", "period"}:
            raise ValueError("Epoch linear accepts warmup_epochs and period")
        warmup = parameters.get("warmup_epochs", 0)
        period = parameters.get("period", training.epochs)
        if (
            type(warmup) is not int
            or type(period) is not int
            or not 0 <= warmup < period
        ):
            raise ValueError("Epoch linear requires 0 <= warmup_epochs < period")
        return
    if training.scheduler == "epoch_cosine":
        if "min_lr" in parameters or "warmup_lr" in parameters:
            if set(parameters) != {"min_lr", "warmup_lr", "warmup_epochs"}:
                raise ValueError(
                    "Cosine with a floor requires min_lr, warmup_lr and warmup_epochs"
                )
            if (
                type(parameters["warmup_epochs"]) is not int
                or parameters["warmup_epochs"] < 0
            ):
                raise ValueError("warmup_epochs must be a nonnegative integer")
            for key in ("min_lr", "warmup_lr"):
                value = parameters[key]
                if (
                    type(value) not in (float, int)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(f"{key} must be finite and nonnegative")
            return
        if set(parameters) - {
            "initial_step",
            "calls_per_epoch",
            "period",
            "warmup_epochs",
        }:
            raise ValueError(
                "Epoch cosine accepts initial_step, calls_per_epoch, period and warmup_epochs"
            )
        for name, value in parameters.items():
            if type(value) is not int or value < (
                0 if name in {"initial_step", "warmup_epochs"} else 1
            ):
                raise ValueError(f"Invalid epoch cosine {name}")
        return
    if training.scheduler == "fractional_exponential":
        gamma = parameters.get("gamma")
        if (
            set(parameters) != {"gamma"}
            or type(gamma) not in (float, int)
            or not 0 < gamma <= 1
        ):
            raise ValueError("Fractional exponential requires gamma in (0,1]")
        return
    if training.scheduler == "exponential":
        _validate_exponential(dict(parameters))
        return
    if training.scheduler == "staged_plateau":
        phases = parameters.get("phases")
        if (
            not isinstance(phases, (tuple, list))
            or not phases
            or any(type(step) is not int or step < 1 for step in phases)
        ):
            raise ValueError("Staged warmup needs one positive duration per phase")
        _validate_plateau(
            {key: value for key, value in parameters.items() if key != "phases"}
        )
        return
    if training.scheduler == "exponential_plateau":
        update_keys = {"decay_steps", "decay_rate", "warmup_steps"}
        _validate_exponential(
            {key: value for key, value in parameters.items() if key in update_keys}
        )
        _validate_plateau(
            {key: value for key, value in parameters.items() if key not in update_keys}
        )
        return
    if training.scheduler == "plateau":
        _validate_plateau(parameters)
        return
    if training.scheduler == "none":
        if parameters:
            raise ValueError(
                "scheduler_parameters must be empty when scheduler is none"
            )
        return
    if training.scheduler == "cosine":
        duration = parameters.get("steps")
        warmup = parameters.get("warmup_steps", 0)
        if (
            set(parameters) - {"steps", "warmup_steps"}
            or type(duration) is not int
            or duration < 1
        ):
            raise ValueError("Cosine requires positive integer steps")
        if type(warmup) is not int or not 0 <= warmup < duration:
            raise ValueError("Cosine warmup_steps must be in [0, steps)")
        return
    if training.scheduler in {"step", "epoch_step"}:
        steps = parameters.get("step_size")
        gamma = parameters.get("gamma")
        if (
            set(parameters) != {"step_size", "gamma"}
            or type(steps) is not int
            or steps < 1
        ):
            raise ValueError("StepLR requires a positive integer step_size and gamma")
        if type(gamma) not in (int, float) or not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("StepLR gamma must be finite and positive")
        return
    if training.scheduler != "noam":
        raise ValueError(f"Unsupported scheduler {training.scheduler!r}")
    expected = {"warmup_epochs", "max_lr", "final_lr"}
    options = {"steps_per_epoch", "initial_step"}
    if not expected.issubset(parameters) or set(parameters) - expected - options:
        raise ValueError(
            "Noam requires warmup_epochs, max_lr, final_lr; optional steps_per_epoch and initial_step"
        )
    if parameters.get("steps_per_epoch", "loader") not in {"loader", "floor"}:
        raise ValueError("Noam steps_per_epoch must be loader or floor")
    offset = parameters.get("initial_step", 0)
    if type(offset) is not int or offset not in {0, 1}:
        raise ValueError("Noam initial_step must be 0 or 1")
    for name in expected:
        value = parameters[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"Noam {name} must be a finite number")
    if not 0 <= parameters["warmup_epochs"] < training.epochs:
        raise ValueError(
            "Noam warmup_epochs must be non-negative and smaller than epochs"
        )
    if min(training.learning_rate, parameters["max_lr"], parameters["final_lr"]) <= 0:
        raise ValueError("Noam learning rates must be positive")


class RawEpsilonAdamW(AdamW):
    """Add epsilon to sqrt(v_t) before second-moment bias correction, as in Uni-Core 0.0.2."""

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            first, second = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state["step"] = torch.zeros(())
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                    if group["amsgrad"]:
                        state["max_exp_avg_sq"] = torch.zeros_like(parameter)
                state["step"].add_(1)
                step = int(state["step"])
                mean = (
                    state["exp_avg"].mul_(first).add_(parameter.grad, alpha=1 - first)
                )
                square = (
                    state["exp_avg_sq"]
                    .mul_(second)
                    .addcmul_(parameter.grad, parameter.grad, value=1 - second)
                )
                if group["amsgrad"]:
                    square = torch.maximum(
                        square, state["max_exp_avg_sq"], out=state["max_exp_avg_sq"]
                    )
                rate = group["lr"] * math.sqrt(1 - second**step) / (1 - first**step)
                if group["weight_decay"]:
                    parameter.mul_(1 - group["lr"] * group["weight_decay"])
                parameter.addcdiv_(mean, square.sqrt().add_(group["eps"]), value=-rate)
        return loss


_OPTIMIZERS = {
    "adam": Adam,
    "adamw": AdamW,
    "adamw_raw_eps": RawEpsilonAdamW,
    "adadelta": Adadelta,
}


def optimizer_name(name: str) -> str:
    implementation = _OPTIMIZERS[name]
    module = (
        "torch.optim"
        if implementation.__module__.startswith("torch.optim.")
        else implementation.__module__
    )
    return f"{module}.{implementation.__name__}"


def build_optimizer(model: nn.Module, training: TrainingConfig) -> Optimizer:
    factory = _OPTIMIZERS[training.optimizer]
    parameters = model.parameters()
    no_decay = getattr(model, "no_weight_decay", None)
    excluded = (
        set(no_decay()) if callable(no_decay) and training.weight_decay else set()
    )
    if training.learning_rate_overrides or excluded or hasattr(model, "warmup_phase"):
        parameters = _parameter_groups(model, training, excluded)
    if factory is Adadelta:
        return Adadelta(
            parameters,
            lr=training.learning_rate,
            weight_decay=training.weight_decay,
            eps=training.optimizer_eps,
            rho=training.adadelta_rho,
        )
    return factory(
        parameters,
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
        amsgrad=training.amsgrad,
        eps=training.optimizer_eps,
        betas=training.optimizer_betas,
    )


def _parameter_groups(
    model: nn.Module, training: TrainingConfig, excluded: set[str]
) -> list[dict[str, object]]:
    overrides = training.learning_rate_overrides
    if any(not isinstance(prefix, str) or not prefix for prefix in overrides):
        raise ValueError("Learning-rate overrides require nonempty parameter prefixes")
    if any(
        isinstance(rate, bool) or not math.isfinite(rate) or rate < 0
        for rate in overrides.values()
    ):
        raise ValueError("Learning-rate overrides must be finite and nonnegative")
    if excluded - set(dict(model.named_parameters())):
        raise ValueError("Weight decay exclusions contain unknown parameters")
    phase_for = getattr(model, "warmup_phase", None)
    groups = {}
    matched = set()
    for name, parameter in model.named_parameters():
        matches = [prefix for prefix in overrides if name.startswith(prefix)]
        if len(matches) > 1:
            raise ValueError(f"Overlapping learning-rate overrides for {name}")
        prefix = matches[0] if matches else ""
        matched.add(prefix)
        phase = phase_for(name) if phase_for else 0
        groups.setdefault((phase, prefix, name in excluded), []).append(parameter)
    for prefix in overrides:
        if prefix not in matched:
            raise ValueError(f"Learning-rate override matches no parameters: {prefix}")
    order = {name: index for index, name in enumerate(("", *overrides))}
    keys = sorted(groups, key=lambda key: (key[0], order[key[1]], not key[2]))
    return [
        {
            "params": groups[phase, prefix, skip],
            "lr": overrides.get(prefix, training.learning_rate),
            "weight_decay": 0.0 if skip else training.weight_decay,
            **({"warmup_phase": phase} if phase_for else {}),
        }
        for phase, prefix, skip in keys
    ]


def build_scheduler(
    optimizer: Optimizer,
    training: TrainingConfig,
    steps_per_epoch: int,
    *,
    num_training_samples: int | None = None,
) -> LRScheduler | None:
    validate_schedule(training)
    if training.scheduler == "none":
        return None
    if training.scheduler == "epoch_cosine":
        if "min_lr" in training.scheduler_parameters:
            return _cosine_with_floor(optimizer, training)
        return _epoch_cosine(optimizer, training)
    if training.scheduler == "epoch_linear":
        return _epoch_linear(optimizer, training)
    if training.scheduler == "fractional_exponential":
        return _fractional_exponential(
            optimizer, training, steps_per_epoch, num_training_samples
        )
    if training.scheduler == "staged_plateau":
        return StagedPlateau(optimizer, **training.scheduler_parameters)
    if training.scheduler == "exponential_plateau":
        return ExponentialPlateau(optimizer, **training.scheduler_parameters)
    if training.scheduler == "exponential":
        return exponential_updates(optimizer, **training.scheduler_parameters)
    if training.scheduler == "polynomial":
        if "warmup_ratio" in training.scheduler_parameters:
            return _dataset_polynomial(optimizer, training, num_training_samples)
        return polynomial_updates(optimizer, **training.scheduler_parameters)
    if training.scheduler == "cosine":
        return cosine_updates(optimizer, **training.scheduler_parameters)
    if training.scheduler == "epoch_step":
        step_size = training.scheduler_parameters["step_size"]
        gamma = training.scheduler_parameters["gamma"]
        return EpochSchedule(optimizer, lambda epoch: gamma ** (epoch // step_size))
    if training.scheduler == "step":
        return StepLR(optimizer, **training.scheduler_parameters)
    if training.scheduler == "plateau":
        if "warmup_steps" in training.scheduler_parameters:
            return WarmupPlateau(optimizer, **training.scheduler_parameters)
        return ReduceLROnPlateau(optimizer, mode="min", **training.scheduler_parameters)
    if training.scheduler_parameters.get("steps_per_epoch") == "floor":
        if num_training_samples is None:
            raise ValueError("Floor schedule requires the training sample count")
        steps_per_epoch = num_training_samples // training.batch_size
    if steps_per_epoch < 1:
        raise ValueError(
            "Noam requires at least one scheduled batch per epoch; reduce batch_size explicitly"
        )
    warmup_steps = training.scheduler_parameters["warmup_epochs"] * steps_per_epoch
    cooldown_steps = training.epochs * steps_per_epoch - warmup_steps
    initial = training.learning_rate
    maximum = training.scheduler_parameters["max_lr"]
    final = training.scheduler_parameters["final_lr"]

    def multiplier(step: int) -> float:
        step += training.scheduler_parameters.get("initial_step", 0)
        if step < warmup_steps:
            return (initial + step * (maximum - initial) / warmup_steps) / initial
        if step < warmup_steps + cooldown_steps:
            factor = (final / maximum) ** (1 / cooldown_steps)
            return maximum * factor ** (step - warmup_steps) / initial
        return final / initial

    return LambdaLR(optimizer, multiplier)
