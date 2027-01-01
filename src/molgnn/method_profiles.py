"""Model-owned presets with explicit source and benchmark boundaries."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from torch import nn

from .objectives import LEGACY_OBJECTIVE, ObjectiveDefinition

LEGACY_PROFILE = "legacy_canonical_v1"


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({name: _freeze(item) for name, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def profile_value(value: object) -> object:
    """Copy a frozen value into its YAML/JSON representation."""
    if isinstance(value, Mapping):
        return {name: profile_value(item) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [profile_value(item) for item in value]
    return value


@dataclass(frozen=True)
class MethodProfile:
    name: str
    parameters: Mapping[str, object]
    training: Mapping[str, object]
    representation: str
    graph_transform: str | None
    required_fields: tuple[str, ...]
    source: str
    source_files: Mapping[str, str]
    tasks: Mapping[str, Mapping[str, object]]
    objective: ObjectiveDefinition = LEGACY_OBJECTIVE
    factory: Callable[..., nn.Module] | None = None
    checkpoint_hashes: Mapping[str, str] = field(default_factory=dict)
    protocol_adaptations: tuple[str, ...] = ()
    target_execution: str = "joint"
    observed_training_only: bool = False
    fixed_parameters: tuple[str, ...] = ()
    evidence: str = "PINNED_SOURCE_PRESET"
    batch_dependent: bool = False
    target_width: int | None = None
    physical_target: str | None = None
    comparison_exclusions: tuple[str, ...] = ()
    dataset_sources: tuple[str, ...] = ("csv_smiles", "qm9")

    def __post_init__(self) -> None:
        for name in (
            "parameters",
            "training",
            "source_files",
            "tasks",
            "checkpoint_hashes",
        ):
            object.__setattr__(self, name, _freeze(getattr(self, name)))
        if {"monitor", "monitor_mode", "device", "num_workers"} & self.training.keys():
            raise ValueError(
                "Method presets must use shared selection and runtime settings"
            )
        if not self.source_files:
            raise ValueError("A method profile requires pinned source file hashes")
        if set(self.fixed_parameters) - self.parameters.keys():
            raise ValueError("Fixed profile parameters must have explicit values")
        if self.target_execution not in {"joint", "independent"}:
            raise ValueError("Target execution must be joint or independent")
        if self.target_width is not None and (
            type(self.target_width) is not int or self.target_width < 1
        ):
            raise ValueError(
                "The required dataset target width must be a positive integer"
            )

    def deviations(
        self,
        parameters: Mapping[str, object],
        training: Mapping[str, object],
        task: Mapping[str, object],
    ) -> dict[str, object]:
        recipe = {
            "learning_rate_overrides": {},
            "amsgrad": False,
            "max_grad_norm": None,
            "grad_norm_scope": "global",
            "ema_warmup": False,
            "optimizer_betas": (0.9, 0.999),
            "adadelta_rho": 0.9,
            "minimum_epochs": 0,
            "min_batch_fraction": 0.0,
            "max_steps": None,
            "ema_decay": None,
            "optimizer_eps": 1e-8,
            "shuffle": True,
            "drop_last": False,
            **self.training,
        }
        deviations = {
            f"{section}.{key}": {
                "source": profile_value(expected),
                "effective": profile_value(actual.get(key)),
            }
            for section, defaults, actual in (
                ("parameters", self.parameters, parameters),
                ("training", recipe, training),
                ("task", self.tasks[task["type"]], task),
            )
            for key, expected in defaults.items()
            if _freeze(actual.get(key)) != expected
        }
        for key in sorted(
            parameters.keys() - self.parameters.keys() - {"pretrained_checkpoint"}
        ):
            deviations[f"parameters.{key}"] = {
                "source": "UNKNOWN",
                "effective": profile_value(parameters[key]),
            }
        return deviations
