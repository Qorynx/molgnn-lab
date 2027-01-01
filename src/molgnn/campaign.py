"""Resolve a frozen method cohort and its shared inputs before fitting any seed."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .benchmark_comparison import comparison_domain
from .config import ResolvedConfig, to_serializable_dict
from .hooks import LoadedHook
from .provenance import (
    ProvenanceError,
    content_hash,
    hardware_identity,
    read_json_object,
    write_json_once,
)
from .registry import ModelSpec
from .run_contracts import (
    RunFailure,
    RunnerError,
    _ResolvedModelPlan,
    _SeedSplitData,
    _SharedDatasetData,
)
from .run_preparation import (
    _effective_graph_transform,
    _preflight_model,
    _prepare_seed_splits,
    _prepare_shared_dataset,
    _prepare_shared_geometry,
    _resolve_model_plan,
    method_settings,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedCampaign:
    root: Path
    config: ResolvedConfig
    shared: _SharedDatasetData
    seed_splits: dict[int, _SeedSplitData]
    plans: tuple[_ResolvedModelPlan, ...]
    manifest: dict
    failures: tuple[RunFailure, ...]
    preprocessing_seconds: dict


def _prepare_methods(
    config: ResolvedConfig,
    specs: Sequence[ModelSpec],
    shared: _SharedDatasetData,
    preflight_split: _SeedSplitData,
    plan_payload: dict,
    costs: dict,
) -> tuple[_SharedDatasetData, tuple[_ResolvedModelPlan, ...], tuple[RunFailure, ...]]:
    plans: list[_ResolvedModelPlan] = []
    failures: list[RunFailure] = []
    candidates = []
    for spec in specs:
        try:
            plan = _resolve_model_plan(config, spec, shared.context)
            settings = method_settings(plan, config)
            candidates.append((plan, settings))
        except Exception as exc:
            logger.exception("Cannot resolve method %s", spec.name)
            failures.extend(
                _failures_for_model(
                    spec.name, config.experiment.seeds, "preflight", exc
                )
            )
    geometry_started = time.perf_counter()
    try:
        shared = _prepare_shared_geometry(shared, [plan.spec for plan, _ in candidates])
    except RunnerError as exc:
        logger.exception("Shared geometry failed")
        for plan, _ in candidates:
            if plan.spec.geometry_requirement != "none":
                failures.extend(
                    _failures_for_model(
                        plan.spec.name, config.experiment.seeds, "geometry", exc
                    )
                )
        candidates = [
            (plan, settings)
            for plan, settings in candidates
            if plan.spec.geometry_requirement == "none"
        ]
    costs["geometry"] = time.perf_counter() - geometry_started
    plan_payload["geometry"] = shared.metadata.get("geometry")
    plan_payload["methods"] = {}
    for plan, settings in candidates:
        name = plan.spec.name
        try:
            graph_transform = _effective_graph_transform(plan, shared.dataset)
            plan = replace(plan, graph_transform=graph_transform)
            _preflight_model(plan, shared, preflight_split, graph_transform)
        except Exception as exc:
            logger.exception("Preflight failed for %s", name)
            failures.extend(
                _failures_for_model(name, config.experiment.seeds, "preflight", exc)
            )
            continue
        plans.append(plan)
        settings["representation_id"] = content_hash(
            {
                "model": name,
                "profile": settings["profile_id"],
                "representation": settings["representation"],
                "transform": settings["graph_transform"],
                "release": shared.release["release_id"],
                "schema": shared.context.feature_schema_version,
                "runtime": shared.metadata["runtime"],
                "geometry": shared.metadata.get("geometry")
                if plan.spec.geometry_requirement != "none"
                else None,
            }
        )
        settings["comparison"] = comparison_domain(settings, shared.metadata)
        plan_payload["methods"][name] = settings
    return shared, tuple(plans), tuple(failures)


def prepare_campaign(
    config: ResolvedConfig,
    specs: Sequence[ModelSpec],
    benchmark_root: Path,
    *,
    featurizer: LoadedHook | None,
    phase: str,
    resume: bool,
) -> PreparedCampaign:
    started = time.perf_counter()
    shared = _prepare_shared_dataset(config, featurizer=featurizer, phase=phase)
    dataset_seconds = time.perf_counter() - started
    seed_splits = _prepare_seed_splits(config, shared, config.experiment.seeds)
    preflight_split = seed_splits[config.experiment.seeds[0]]
    plan_payload = {
        "schema_version": 1,
        "phase": phase,
        "config": to_serializable_dict(config),
        "models": [spec.name for spec in specs],
        "seeds": list(config.experiment.seeds),
        "runtime": shared.metadata["runtime"],
        "dataset": shared.release,
        "partitions": {str(seed): item.partition for seed, item in seed_splits.items()},
        "target_support": {
            str(seed): item.target_support for seed, item in seed_splits.items()
        },
        "protocol": {
            "selection": "first_strict_improvement_on_validation"
            if phase == "tune"
            else "exploratory",
            "trial_policy": "one_config_per_method_and_seed",
            "retry_policy": "no_automatic_retries",
            "metric_definitions": shared.metadata["metric_definitions"],
            "primary_monitor": config.training.monitor,
            "monitor_mode": config.training.monitor_mode,
            "evaluation_order": "frozen_split_order",
            "test_access": "after_lock" if phase == "tune" else "after_training",
        },
    }
    costs = {"dataset": dataset_seconds, "representations": {}}
    shared, plans, failures = _prepare_methods(
        config, specs, shared, preflight_split, plan_payload, costs
    )
    plan_payload["preflight_failures"] = [
        _run_failure_mapping(item) for item in failures
    ]
    if phase == "tune":
        plan_payload["hardware"] = hardware_identity(config.training.device)
        plan_payload["attempt_schema"] = 1
    plan_id = content_hash(plan_payload)
    frozen = {"plan_id": plan_id, **plan_payload}
    plan_path = benchmark_root / "benchmark_plan.json"
    if resume:
        recorded = read_json_object(plan_path)
        if content_hash(recorded) != content_hash(frozen):
            raise ProvenanceError("Benchmark plan changed since tuning began")
        frozen = recorded
    else:
        write_json_once(plan_path, frozen)
    shared = replace(shared, metadata={**shared.metadata, "benchmark_plan_id": plan_id})
    return PreparedCampaign(
        benchmark_root, config, shared, seed_splits, plans, frozen, failures, costs
    )


def _failures_for_model(
    model_name: str,
    seeds: Sequence[int],
    stage: str,
    error: Exception,
) -> tuple[RunFailure, ...]:
    return tuple(_run_failure(model_name, seed, stage, error) for seed in seeds)


def _run_failure(
    model_name: str,
    seed: int,
    stage: str,
    error: Exception,
) -> RunFailure:
    return RunFailure(
        model_name=model_name,
        seed=seed,
        stage=stage,
        error_type=type(error).__name__,
        error_message=str(error)[:500],
    )


def _run_failure_mapping(failure: RunFailure) -> dict[str, object]:
    return {
        "model": failure.model_name,
        "seed": failure.seed,
        "stage": failure.stage,
        "error_type": failure.error_type,
        "error_message": failure.error_message,
    }
