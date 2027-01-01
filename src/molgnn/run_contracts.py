"""State passed between preparation, execution and reporting."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .artifacts import RunPaths
from .config import ResolvedConfig, TrainingConfig
from .dataset import MolecularDataset, PreparedDataset
from .featurizer import FeatureSchema
from .hooks import LoadedHook
from .method_profiles import LEGACY_PROFILE
from .registry import BuildContext, ModelSpec
from .splits import SplitIndices
from .tasks import TargetScalerState
from .transforms import GraphTransform


class RunnerError(RuntimeError):
    """Raised for orchestration failures after lifecycle artifacts are created."""


@dataclass(frozen=True)
class ResolvedModelRun:
    """Effective model and training configuration for one seed run."""

    model_name: str
    parameters: Mapping[str, object]
    training: TrainingConfig
    seed: int
    profile: str = LEGACY_PROFILE


@dataclass(frozen=True)
class RunFailure:
    """One isolated model-seed failure returned by benchmark orchestration."""

    model_name: str
    seed: int
    stage: str
    error_type: str
    error_message: str


@dataclass(frozen=True)
class BenchmarkResult:
    """Benchmark outcome and its experiment-level aggregate artifact."""

    completed: tuple[Path, ...]
    failed: tuple[RunFailure, ...]
    summary_path: Path | None = None
    leaderboard_path: Path | None = None
    aggregate_path: Path | None = None


@dataclass(frozen=True)
class _SharedDatasetData:
    """Dataset state shared by every model and training seed."""

    dataset: MolecularDataset
    feature_schema: FeatureSchema
    context: BuildContext
    metadata: Mapping[str, object]
    release: Mapping[str, object]


@dataclass(frozen=True)
class _SeedSplitData:
    """One reproducible split and training-target scaler for a run seed."""

    split_seed: int | None
    splits: SplitIndices
    scaler: TargetScalerState | None
    split_records: tuple[Mapping[str, object], ...]
    partition: Mapping[str, object]
    target_support: Mapping[str, object]


@dataclass(frozen=True)
class _ResolvedModelPlan:
    spec: ModelSpec
    parameters: Mapping[str, object]
    training: TrainingConfig
    graph_transform: GraphTransform | None


@dataclass(frozen=True)
class RunExecution:
    config: ResolvedConfig
    model_spec: ModelSpec
    resolved_run: ResolvedModelRun
    prepared: PreparedDataset
    shared: _SharedDatasetData
    seed_split: _SeedSplitData
    paths: RunPaths
    training_strategy: LoadedHook | None = None
