"""Shared data, partitions, geometry and model preflight preparation."""

from __future__ import annotations

import gc
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor
from torch_geometric.loader import DataLoader as PyGDataLoader

from .config import (
    ModelConfig,
    ResolvedConfig,
    merge_training,
    resolve_training_config,
    to_serializable_dict,
)
from .dataset import MolecularDataset
from .dataset_sources import (
    DatasetSourceError,
    DatasetSourceResult,
    load_dataset,
    validate_source_request,
)
from .geometry import GeometryError, prepare_geometry_dataset
from .hooks import LoadedHook
from .method_profiles import LEGACY_PROFILE
from .methods import optimization_task, runtime_spec, select_method_profile
from .metrics import METRIC_DEFINITIONS
from .protocol import dataset_manifest, partition_manifest, training_support
from .provenance import runtime_identity
from .recipes import validate_schedule
from .registry import (
    BuildContext,
    ModelSpec,
    build_model,
    resolve_initialization,
    resolve_model_parameters,
    validate_required_batch_fields,
)
from .run_contracts import (
    ResolvedModelRun,
    RunnerError,
    _ResolvedModelPlan,
    _SeedSplitData,
    _SharedDatasetData,
)
from .splits import make_split, split_rows
from .target_views import independent_targets
from .tasks import TargetScalerState, fit_target_scaler
from .transforms import GraphTransform, get_graph_transform


def _prepare_shared_dataset(
    config: ResolvedConfig,
    *,
    featurizer: LoadedHook | None = None,
    training_strategy: LoadedHook | None = None,
    phase: str = "exploratory",
) -> _SharedDatasetData:
    try:
        source_result = load_dataset(
            config.data,
            config.task,
            featurizer=None if featurizer is None else featurizer.callback,
            feature_schema_version=None if featurizer is None else featurizer.reference,
        )
    except DatasetSourceError as exc:
        raise RunnerError(
            f"could not load dataset source '{config.data.source}': {exc}"
        ) from exc
    _validate_source_result_targets(source_result, config)
    dataset = source_result.dataset
    print(
        f"dataset: valid={source_result.summary.valid_rows} "
        f"skipped={source_result.summary.skipped_rows}"
    )
    schema = source_result.feature_schema
    context = BuildContext(
        atom_dim=schema.atom_dim,
        bond_dim=schema.bond_dim,
        num_targets=config.num_targets,
        feature_schema_version=schema.version,
    )
    metadata: dict[str, object] = {
        "phase": phase,
        "runtime": runtime_identity(),
        "metric_definitions": METRIC_DEFINITIONS,
        "dataset_source": config.data.source,
        "dataset_fingerprint": source_result.fingerprint,
        "feature_schema_version": schema.version,
        "dataset_summary": source_result.summary.to_artifact_dict(),
    }
    if source_result.metadata:
        metadata["dataset_source_metadata"] = dict(source_result.metadata)
    hook_references = {
        name: hook.reference
        for name, hook in (
            ("featurizer", featurizer),
            ("training_strategy", training_strategy),
        )
        if hook is not None
    }
    if hook_references:
        metadata["runtime_hooks"] = hook_references
    release = dataset_manifest(config, dataset, metadata)
    metadata["dataset_release_id"] = release["release_id"]
    return _SharedDatasetData(
        dataset=dataset,
        feature_schema=schema,
        context=context,
        metadata=metadata,
        release=release,
    )


def _prepare_seed_splits(
    config: ResolvedConfig,
    shared: _SharedDatasetData,
    run_seeds: Sequence[int],
) -> dict[int, _SeedSplitData]:
    """Create one split/scaler state per effective split seed and reuse it."""

    cached: dict[int | None, _SeedSplitData] = {}
    resolved: dict[int, _SeedSplitData] = {}
    for run_seed in run_seeds:
        split_seed = _resolve_split_seed(config, run_seed)
        split_data = cached.get(split_seed)
        if split_data is None:
            split_data = _prepare_seed_split(config, shared, run_seed, split_seed)
            cached[split_seed] = split_data
        resolved[run_seed] = split_data
    return resolved


def _prepare_shared_geometry(
    shared: _SharedDatasetData,
    specs: Sequence[ModelSpec],
) -> _SharedDatasetData:
    """Materialize one coordinate view shared by every selected 3-D model."""

    if not any(spec.geometry_requirement != "none" for spec in specs):
        return shared
    try:
        geometry = prepare_geometry_dataset(shared.dataset)
    except GeometryError as exc:
        names = ", ".join(
            spec.name for spec in specs if spec.geometry_requirement != "none"
        )
        raise RunnerError(
            f"could not prepare shared geometry for model(s) {names}: {exc}"
        ) from exc
    metadata = dict(shared.metadata)
    metadata.update(geometry.metadata())
    return replace(shared, dataset=geometry.dataset, metadata=metadata)


def _resolve_split_seed(config: ResolvedConfig, run_seed: int) -> int | None:
    """Return the split RNG seed, or ``None`` for a fixed predefined split."""

    if config.data.split == "predefined":
        return None
    if config.data.split_seed is not None:
        return config.data.split_seed
    if config.data.split_seed_mode == "first_experiment_seed":
        return config.experiment.seeds[0]
    return run_seed


def _prepare_seed_split(
    config: ResolvedConfig,
    shared: _SharedDatasetData,
    run_seed: int,
    split_seed: int | None,
) -> _SeedSplitData:
    """Build one validated partition and train-only scaler for a run seed."""

    effective_seed = run_seed if split_seed is None else split_seed
    splits = make_split(shared.dataset, config.data, effective_seed)
    split_records = tuple(dict(row) for row in split_rows(splits, shared.dataset))
    partition = partition_manifest(
        shared.release,
        split_records,
        reject_overlap=shared.metadata["phase"] == "tune",
        order={name: getattr(splits, name) for name in ("train", "validation", "test")},
    )
    support = training_support(
        shared.dataset,
        splits.train,
        config,
        release=shared.release,
        require_supported=shared.metadata["phase"] == "tune",
    )
    split_label = "predefined" if split_seed is None else str(split_seed)
    print(
        f"split (seed={split_label}): train={len(splits.train)} "
        f"validation={len(splits.validation)} test={len(splits.test)}"
    )
    scaler: TargetScalerState | None = None
    if config.task.type == "regression" and config.task.target_scaling:
        scaler = fit_target_scaler(
            shared.dataset,
            splits.train,
            feature_schema=shared.feature_schema,
            num_targets=shared.context.num_targets,
        )
    return _SeedSplitData(
        split_seed=split_seed,
        splits=splits,
        scaler=scaler,
        split_records=split_records,
        partition=partition,
        target_support=support,
    )


def _resolve_model_plan(
    config: ResolvedConfig,
    spec: ModelSpec,
    context: BuildContext,
    *,
    compatibility_parameters: Mapping[str, object] | None = None,
) -> _ResolvedModelPlan:
    override = config.model_overrides.get(spec.name)
    profile_name = LEGACY_PROFILE if override is None else override.profile
    spec = select_method_profile(spec, profile_name)
    profile = spec.selected_profile
    if profile is not None and config.data.source not in profile.dataset_sources:
        raise RunnerError(
            f"Profile '{profile.name}' requires a supported dataset source: {', '.join(profile.dataset_sources)}"
        )
    if profile is not None and config.task.type not in profile.tasks:
        raise RunnerError(
            f"Profile '{profile.name}' supports task type(s): {', '.join(profile.tasks)}"
        )
    if (
        profile is not None
        and profile.target_width is not None
        and profile.target_width != context.num_targets
    ):
        raise RunnerError(
            f"Profile '{profile.name}' requires {profile.target_width} targets, got {context.num_targets}"
        )
    if profile is not None and profile.physical_target is not None:
        if tuple(name.casefold() for name in config.data.target_columns) != (
            profile.physical_target,
        ):
            raise RunnerError(
                f"Profile '{profile.name}' requires target column '{profile.physical_target}'"
            )
        if config.target_scaling_explicit and config.task.target_scaling:
            raise RunnerError(
                f"Profile '{profile.name}' requires unscaled labels in the physical target units"
            )
    parameters = dict(compatibility_parameters or {})
    training_overrides: Mapping[str, object] = {}
    if override is not None:
        parameters.update(override.parameters)
        training_overrides = override.training
    resolved_parameters = resolve_model_parameters(spec, parameters, context)
    spec = runtime_spec(spec, resolved_parameters)
    effective_overrides = dict(training_overrides)
    if profile is not None:
        recipe = merge_training(profile.training, config.explicit_training)
        effective_overrides = merge_training(recipe, training_overrides)
    training = resolve_training_config(
        config.training, effective_overrides, config.task
    )
    validate_schedule(training)
    return _ResolvedModelPlan(
        spec=spec,
        parameters=resolved_parameters,
        training=training,
        graph_transform=get_graph_transform(spec.graph_transform_name),
    )


def method_settings(
    plan: _ResolvedModelPlan, config: ResolvedConfig
) -> dict[str, object]:
    """The recipe frozen before training, also displayed by benchmark --dry-run."""
    spec = plan.spec
    profile = spec.selected_profile
    effective = to_serializable_dict(replace(config, training=plan.training))
    task = optimization_task(spec, config)
    return {
        "profile_id": LEGACY_PROFILE if profile is None else profile.name,
        "parameters": dict(plan.parameters),
        "initialization": resolve_initialization(spec, plan.parameters),
        "training": effective["training"],
        "optimization_task": task,
        "evaluation_task": effective["task"],
        "representation": profile.representation if profile else LEGACY_PROFILE,
        "graph_transform": spec.graph_transform_name,
        "geometry_requirement": spec.geometry_requirement,
        "training_only_geometry": getattr(
            spec.factory, "training_only_geometry", False
        ),
        "batch_dependent": spec.batch_dependent,
        "calibration_policy": getattr(spec.factory, "calibration_policy", None),
        "comparison_exclusions": list(profile.comparison_exclusions) if profile else [],
        "target_execution": profile.target_execution if profile else "joint",
        "source_deviations": None
        if profile is None
        else profile.deviations(plan.parameters, effective["training"], task),
    }


def preview_methods(
    config: ResolvedConfig, specs: Sequence[ModelSpec]
) -> dict[str, object]:
    from .transforms import register_builtin_transforms

    validate_source_request(config.data, config.task)
    register_builtin_transforms()
    # Dataset dimensions are injected only by build_model, after this resolution.
    context = BuildContext(1, 1, config.num_targets)
    return {
        spec.name: method_settings(_resolve_model_plan(config, spec, context), config)
        for spec in specs
    }


def _preflight_model(
    plan: _ResolvedModelPlan,
    shared: _SharedDatasetData,
    seed_split: _SeedSplitData,
    graph_transform: GraphTransform | None,
) -> None:
    try:
        representative_count = min(
            plan.training.batch_size, len(seed_split.splits.train)
        )
        indices = seed_split.splits.train[:representative_count]
        samples = []
        for index in indices:
            sample = shared.dataset[index]
            samples.append(
                sample if graph_transform is None else graph_transform(sample)
            )
        batch = next(iter(PyGDataLoader(samples, batch_size=representative_count)))
        validate_required_batch_fields(batch, plan.spec)
        context = shared.context
        if independent_targets(plan.spec, context.num_targets):
            context = replace(context, num_targets=1)
            batch.y = batch.y[:, :1]
            batch.y_mask = batch.y_mask[:, :1]
        model = build_model(plan.spec, plan.parameters, context)
        model.eval()
        with torch.inference_mode():
            predictions = getattr(model, "forward_preflight", model)(batch)
        targets = getattr(batch, "y", None)
        if not isinstance(predictions, Tensor) or not isinstance(targets, Tensor):
            raise RunnerError(
                f"model '{plan.spec.name}' preflight must produce a Tensor "
                "and receive batch.y"
            )
        if not torch.isfinite(predictions).all():
            raise RunnerError(
                f"model '{plan.spec.name}' produced a non-finite preflight prediction"
            )
        expected_shape = (targets.shape[0], context.num_targets)
        if tuple(predictions.shape) != expected_shape:
            raise RunnerError(
                f"model '{plan.spec.name}' output shape {tuple(predictions.shape)} "
                f"does not match {expected_shape}"
            )
    finally:
        gc.collect()


def _effective_graph_transform(
    plan: _ResolvedModelPlan,
    dataset: MolecularDataset,
) -> GraphTransform | None:
    """Skip a bundled derivation when a featurizer supplies its required output.

    Optional model fields intentionally do not participate in this decision:
    a valid prepared 2D PotentialNet sample, for example, has no spatial
    Stage-2 inputs.  The selected model validates any optional-field grouping.
    """

    transform = plan.graph_transform
    if transform is None or plan.spec.selected_profile is not None:
        return transform
    if plan.spec.transform_output_fields:
        derived_fields = tuple(
            field
            for field in plan.spec.transform_output_fields
            if field in plan.spec.required_batch_fields
        )
    else:
        derived_fields = tuple(
            field
            for field in plan.spec.required_batch_fields
            if field not in {"x", "edge_index", "edge_attr", "batch"}
        )
    derived_fields = tuple(
        field for field in derived_fields if field not in {"atomic_number", "pos"}
    )
    if not derived_fields:
        return transform

    availability = {
        field: all(
            isinstance(getattr(sample, field, None), Tensor) for sample in dataset
        )
        for field in derived_fields
    }
    if all(availability.values()):
        return None
    return transform


def _effective_model_config(
    config: ResolvedConfig,
    resolved_run: ResolvedModelRun,
    *,
    output_dir: Path,
    experiment_name: str,
) -> ResolvedConfig:
    return replace(
        config,
        experiment=replace(
            config.experiment,
            name=experiment_name,
            seed=resolved_run.seed,
            output_dir=output_dir,
        ),
        model=ModelConfig(
            name=resolved_run.model_name,
            parameters=resolved_run.parameters,
            profile=resolved_run.profile,
        ),
        training=resolved_run.training,
    )


def _validate_source_result_targets(
    source_result: DatasetSourceResult,
    config: ResolvedConfig,
) -> None:
    if source_result.summary.num_targets != config.num_targets:
        raise RunnerError(
            f"dataset source '{config.data.source}' reports "
            f"{source_result.summary.num_targets} target(s), but config declares "
            f"{config.num_targets}"
        )


def _validate_tuning_config(
    config: ResolvedConfig,
    specs: Sequence[ModelSpec],
    featurizer: LoadedHook | None,
) -> None:
    if featurizer is not None or config.data.source not in {
        "csv_smiles",
        "qm9",
        "pdbbind_complex",
    }:
        raise RunnerError(
            "Locked tuning requires a built-in dataset source and featurizer"
        )
    if config.data.split != "predefined" and config.data.split_seed is None:
        raise RunnerError(
            "Tuning requires data.split_seed independent of training seeds, or a predefined split"
        )
    monitor = config.training.monitor
    if monitor == "loss" or monitor.startswith("train_"):
        raise RunnerError("Tuning requires a validation monitor")
    metric = monitor.removeprefix("val_")
    mode = "min" if metric in {"loss", "mae", "rmse"} else "max"
    if config.training.monitor_mode != mode:
        raise RunnerError(f"Tuning requires monitor_mode='{mode}' for {monitor}")
    for spec in specs:
        override = config.model_overrides.get(spec.name)
        training = resolve_training_config(
            config.training, {} if override is None else override.training, config.task
        )
        if (training.device, training.num_workers) != (
            config.training.device,
            config.training.num_workers,
        ):
            raise RunnerError("Tuning requires shared device and num_workers")
        if (training.monitor, training.monitor_mode) != (
            config.training.monitor,
            config.training.monitor_mode,
        ):
            raise RunnerError(
                "Tuning requires a shared validation monitor and monitor_mode"
            )
