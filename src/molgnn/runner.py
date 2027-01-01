"""Shared single-model and dataset-driven benchmark orchestration."""

from __future__ import annotations

import gc
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from filelock import FileLock

from .artifacts import (
    RunPaths,
    claim_experiment_directory,
    write_json_atomic,
)
from .attempts import TuningAttempts, campaign_root
from .campaign import (
    PreparedCampaign,
    _failures_for_model,
    _run_failure,
    _run_failure_mapping,
    prepare_campaign,
)
from .config import ResolvedConfig
from .dataset import PreparedDataset, prepare_model_samples
from .execution import _run_model_seed
from .hooks import LoadedHook
from .method_profiles import LEGACY_PROFILE
from .models.registration import register_builtin_models
from .registry import (
    ModelSpec,
    get_model_spec,
    resolve_benchmark_models,
)
from .reporting import _aggregate_experiment_metrics, _summary_row
from .run_contracts import (
    BenchmarkResult,
    ResolvedModelRun,
    RunExecution,
    RunFailure,
    RunnerError,
    _ResolvedModelPlan,
)
from .run_preparation import (
    _effective_graph_transform,
    _effective_model_config,
    _preflight_model,
    _prepare_seed_splits,
    _prepare_shared_dataset,
    _prepare_shared_geometry,
    _resolve_model_plan,
    _validate_tuning_config,
)
from .transforms import register_builtin_transforms

logger = logging.getLogger(__name__)


def run_benchmark(
    config: ResolvedConfig,
    *,
    featurizer: LoadedHook | None = None,
    phase: str = "exploratory",
    resume: bool = False,
) -> BenchmarkResult:
    """Run selected models in model-outer, seed-inner order.

    Dataset loading happens once. Split/scaler state is reused according to the
    configured split-seed policy, while model-specific transformed samples are
    prepared once and reused by every seed for that model. Failures are returned
    instead of aborting later models.
    """
    register_builtin_models()
    register_builtin_transforms()
    specs = resolve_benchmark_models(config.models, families=config.model_families)
    _validate_selected_overrides(config, specs)
    if phase not in {"exploratory", "tune"}:
        raise RunnerError("benchmark phase must be exploratory or tune")
    if phase == "tune":
        _validate_tuning_config(config, specs, featurizer)
    if resume and phase != "tune":
        raise RunnerError("Only tune campaigns support resume")
    directory = campaign_root if resume else claim_experiment_directory
    root = directory(config.experiment.output_dir, config.experiment.name)
    with FileLock(root / ".campaign.lock", timeout=0):
        if resume and any(
            (root / artifact).exists()
            for artifact in (
                "aggregate_metrics.json",
                "selection.lock.json",
                "evaluation",
            )
        ):
            raise RunnerError("Cannot resume a finalized campaign")
        campaign = prepare_campaign(
            config, specs, root, featurizer=featurizer, phase=phase, resume=resume
        )
        return _run_campaign(campaign, resume=resume)


def _run_campaign(campaign: PreparedCampaign, *, resume: bool) -> BenchmarkResult:
    config = campaign.config
    benchmark_root = campaign.root
    plan_payload = campaign.manifest
    phase = plan_payload["phase"]
    failures = list(campaign.failures)
    costs = campaign.preprocessing_seconds
    completed: list[Path] = []
    model_rows = {model: [] for model in plan_payload["models"]}
    model_training = {model: config.training for model in plan_payload["models"]}
    attempts = None
    if phase == "tune":
        attempts = TuningAttempts(benchmark_root, plan_payload, resume=resume)
        attempts.record_costs(costs)
        failures.extend(attempts.failures.values())
        for (model, seed), directory in attempts.completed.items():
            completed.append(directory)
            split_seed = campaign.seed_splits[seed].split_seed
            model_rows[model].append(_summary_row(directory, seed, split_seed))
    for plan in campaign.plans:
        name = plan.spec.name
        model_training[name] = plan.training
        outcomes = _run_method(campaign, plan, attempts, failures)
        for directory, summary in outcomes:
            completed.append(directory)
            model_rows[name].append(summary)

    aggregate = _aggregate_experiment_metrics(
        config,
        tuple(plan_payload["models"]),
        model_rows,
        tuple(_run_failure_mapping(item) for item in failures),
        model_training,
        evaluated_split="validation" if phase == "tune" else "test",
    )
    aggregate["preprocessing_seconds"] = attempts.total_costs() if attempts else costs
    if attempts:
        aggregate["attempts"] = attempts.history
    for name, settings in plan_payload["methods"].items():
        aggregate["models"][name]["comparison"] = settings["comparison"]
    aggregate_path = write_json_atomic(
        benchmark_root / "aggregate_metrics.json", aggregate
    )
    return BenchmarkResult(
        completed=tuple(completed),
        failed=tuple(failures),
        aggregate_path=aggregate_path,
    )


def _resolve_run(plan: _ResolvedModelPlan, seed: int) -> ResolvedModelRun:
    profile = plan.spec.selected_profile
    return ResolvedModelRun(
        model_name=plan.spec.name,
        parameters=plan.parameters,
        training=plan.training,
        seed=seed,
        profile=LEGACY_PROFILE if profile is None else profile.name,
    )


def _run_method(
    campaign: PreparedCampaign,
    plan: _ResolvedModelPlan,
    attempts: TuningAttempts | None,
    failures: list[RunFailure],
) -> list[tuple[Path, dict]]:
    model = plan.spec.name
    seeds = campaign.config.experiment.seeds
    indices = None
    if attempts:
        seeds = attempts.remaining(model, seeds)
        if not seeds:
            return []
        split = campaign.seed_splits[seeds[0]].splits
        indices = sorted((*split.train, *split.validation))

    started = time.perf_counter()
    try:
        prepared = prepare_model_samples(
            campaign.shared.dataset, plan.graph_transform, indices=indices
        )
    except Exception as exc:
        logger.exception("Representation preparation failed for %s", model)
        failed = _failures_for_model(model, seeds, "prepare", exc)
        failures.extend(failed)
        if attempts:
            for failure in failed:
                attempts.start(model, failure.seed)
                attempts.finish("failed", failure)
        _cleanup_resources(plan.training.device)
        return []
    finally:
        costs = campaign.preprocessing_seconds
        costs["representations"][model] = time.perf_counter() - started
        if attempts:
            attempts.record_costs(costs)

    completed = []
    output = attempts.output if attempts else campaign.root
    for seed in seeds:
        if attempts:
            attempts.start(model, seed)
        try:
            outcome = _run_seed(campaign, plan, prepared, output, seed)
        except Exception as exc:
            logger.exception("Run failed for model=%s seed=%s", model, seed)
            failure = _run_failure(model, seed, "run", exc)
            failures.append(failure)
            if attempts:
                attempts.finish("failed", failure)
        except KeyboardInterrupt:
            if attempts:
                attempts.finish("interrupted")
            raise
        else:
            if attempts:
                attempts.finish("completed")
            completed.append(outcome)
        finally:
            _cleanup_resources(plan.training.device)
    return completed


def _run_seed(
    campaign: PreparedCampaign,
    plan: _ResolvedModelPlan,
    prepared: PreparedDataset,
    output: Path,
    seed: int,
) -> tuple[Path, dict]:
    resolved = _resolve_run(plan, seed)
    effective = _effective_model_config(
        campaign.config,
        resolved,
        output_dir=campaign.root,
        experiment_name=plan.spec.name,
    )
    split = campaign.seed_splits[seed]
    paths = RunPaths.create(output, plan.spec.name, seed)
    directory = _run_model_seed(
        RunExecution(
            effective, plan.spec, resolved, prepared, campaign.shared, split, paths
        )
    )
    return directory, _summary_row(directory, seed, split.split_seed)


def run_experiment(config: ResolvedConfig) -> Path:
    """Compatibility wrapper running the first configured model and seed."""
    completed = _run_legacy_experiments(
        config,
        (config.experiment.seed,),
        write_summary=False,
    )
    return completed[0]


def run_experiments(
    config: ResolvedConfig,
    *,
    featurizer: LoadedHook | None = None,
    training_strategy: LoadedHook | None = None,
) -> tuple[Path, ...]:
    """Run the CLI lifecycle with optional local featurizer/training hooks."""
    return _run_legacy_experiments(
        config,
        config.experiment.seeds,
        write_summary=True,
        featurizer=featurizer,
        training_strategy=training_strategy,
    )


def _run_legacy_experiments(
    config: ResolvedConfig,
    seeds: Sequence[int],
    *,
    write_summary: bool,
    featurizer: LoadedHook | None = None,
    training_strategy: LoadedHook | None = None,
) -> tuple[Path, ...]:
    register_builtin_models()
    register_builtin_transforms()
    if config.model_families is not None:
        raise RunnerError(
            "model_families requires benchmark, not the single-model train command"
        )
    claim_experiment_directory(config.experiment.output_dir, config.experiment.name)
    shared = _prepare_shared_dataset(
        config,
        featurizer=featurizer,
        training_strategy=training_strategy,
    )
    spec = get_model_spec(config.model.name)
    seed_splits = _prepare_seed_splits(config, shared, seeds)
    plan = _resolve_model_plan(
        config,
        spec,
        shared.context,
        compatibility_parameters=config.model.parameters,
    )
    shared = _prepare_shared_geometry(shared, (plan.spec,))
    graph_transform = _effective_graph_transform(plan, shared.dataset)
    _preflight_model(plan, shared, seed_splits[seeds[0]], graph_transform)
    prepared = prepare_model_samples(shared.dataset, graph_transform)
    completed: list[Path] = []
    summary_rows: list[dict[str, object]] = []
    failed_rows: list[dict[str, object]] = []

    try:
        for seed in seeds:
            seed_split = seed_splits[seed]
            resolved_run = _resolve_run(plan, seed)
            effective_config = _effective_model_config(
                config,
                resolved_run,
                output_dir=config.experiment.output_dir,
                experiment_name=config.experiment.name,
            )
            try:
                paths = RunPaths.create(
                    config.experiment.output_dir,
                    config.experiment.name,
                    seed,
                )
                run_dir = _run_model_seed(
                    RunExecution(
                        effective_config,
                        plan.spec,
                        resolved_run,
                        prepared,
                        shared,
                        seed_split,
                        paths,
                        training_strategy=training_strategy,
                    )
                )
            except Exception as exc:
                logger.exception("Run failed for model=%s seed=%s", spec.name, seed)
                failed_row: dict[str, object] = {
                    "seed": seed,
                    "split_seed": seed_split.split_seed,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:500],
                }
                failed_rows.append(failed_row)
                summary_rows.append(failed_row)
            else:
                completed.append(run_dir)
                summary_rows.append(_summary_row(run_dir, seed, seed_split.split_seed))
            finally:
                _cleanup_resources(plan.training.device)
    finally:
        del prepared
        _cleanup_resources(plan.training.device)

    if write_summary and summary_rows:
        root_paths = RunPaths.create(
            config.experiment.output_dir,
            config.experiment.name,
            config.experiment.seeds[0],
            initialize_status=False,
        )
        root_paths.write_summary(summary_rows)
        root_paths.write_aggregate_metrics(
            _aggregate_experiment_metrics(
                config,
                (spec.name,),
                {spec.name: summary_rows},
                tuple(
                    {"model": spec.name, "stage": "run", **item} for item in failed_rows
                ),
                {spec.name: plan.training},
                configured_seeds=tuple(seeds),
            )
        )
    if failed_rows:
        failed_seeds = ", ".join(str(item["seed"]) for item in failed_rows)
        raise RunnerError(f"one or more seeds failed: {failed_seeds}")
    return tuple(completed)


def _validate_selected_overrides(
    config: ResolvedConfig,
    specs: Sequence[ModelSpec],
) -> None:
    selected = {spec.name for spec in specs}
    inactive = sorted(set(config.model_overrides) - selected)
    if inactive:
        names = ", ".join(inactive)
        raise RunnerError(f"model override(s) do not match selected models: {names}")


def _cleanup_resources(device: str) -> None:
    gc.collect()
    if torch.cuda.is_available() and device in {"cuda", "auto"}:
        torch.cuda.empty_cache()


__all__ = [
    "BenchmarkResult",
    "ResolvedModelRun",
    "RunFailure",
    "RunnerError",
    "run_benchmark",
    "run_experiment",
    "run_experiments",
]
