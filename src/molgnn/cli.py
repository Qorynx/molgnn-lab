"""Command-line entry points for the MolGNN project."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from . import __version__

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .registry import ModelSpec


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser without importing heavy dependencies."""
    parser = argparse.ArgumentParser(
        prog="molgnn",
        description="Architecture-only framework for molecular and complex GNNs.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    validate_parser = subparsers.add_parser(
        "validate-config",
        help="Validate an experiment YAML configuration.",
    )
    validate_parser.add_argument("--config", required=True, help="Path to YAML config.")
    validate_parser.set_defaults(handler=_validate_config)

    train_parser = subparsers.add_parser(
        "train",
        help="Run one configured experiment.",
    )
    train_parser.add_argument("--config", required=True, help="Path to YAML config.")
    train_parser.add_argument(
        "--featurizer",
        metavar="SPEC",
        help="Custom featurizer as module_or_path.py:top_level_callable.",
    )
    train_parser.add_argument(
        "--training-strategy",
        metavar="SPEC",
        help="Custom training strategy as module_or_path.py:top_level_callable.",
    )
    train_parser.set_defaults(handler=_train)

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Run the selected multi-model benchmark from a YAML config.",
    )
    benchmark_parser.add_argument(
        "--config", required=True, help="Path to YAML config."
    )
    benchmark_parser.set_defaults(handler=_benchmark)
    benchmark_parser.add_argument(
        "--families", nargs="+", help="Override model selection by family (union)."
    )
    benchmark_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show selected models without loading data or training.",
    )

    tune_parser = subparsers.add_parser(
        "tune", help="Fit a development cohort without evaluating test."
    )
    tune_parser.add_argument("--config", required=True)
    tune_mode = tune_parser.add_mutually_exclusive_group()
    tune_mode.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted campaign from its first unfinished model and seed.",
    )
    tune_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the tuning policy and show each effective recipe before reading data.",
    )
    tune_parser.set_defaults(handler=_benchmark, families=None, phase="tune")

    lock_parser = subparsers.add_parser(
        "lock-selection", help="Lock all completed runs in a tune campaign."
    )
    lock_parser.add_argument("--run-root", required=True)
    lock_parser.set_defaults(handler=_lock_selection)

    evaluate_parser = subparsers.add_parser(
        "evaluate-locked", help="Evaluate every run in a selection lock once."
    )
    evaluate_parser.add_argument("--selection", required=True)
    evaluate_parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue pending runs under the original selection lock.",
    )
    evaluate_parser.set_defaults(handler=_evaluate_locked)

    list_parser = subparsers.add_parser(
        "list-models", help="List models and their taxonomy labels."
    )
    list_parser.add_argument("--families", nargs="+")
    list_parser.add_argument(
        "--format", dest="output_format", choices=("text", "json"), default="text"
    )
    list_parser.set_defaults(handler=_list_models)

    families_parser = subparsers.add_parser(
        "list-families", help="List overlapping architecture families."
    )
    families_parser.set_defaults(handler=_list_families)

    describe_parser = subparsers.add_parser(
        "describe-model",
        help="Show the runtime integration contract for one built-in model.",
    )
    describe_parser.add_argument(
        "--model", required=True, help="Registered model name."
    )
    describe_parser.add_argument(
        "--profile", default="legacy_canonical_v1", help="Method profile name."
    )
    describe_parser.add_argument(
        "--format",
        dest="output_format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    describe_parser.set_defaults(handler=_describe_model)

    smoke_parser = subparsers.add_parser(
        "moleculenet-smoke",
        help="Run the lightweight compatibility matrix for MoleculeNet schemas.",
    )
    smoke_selection = smoke_parser.add_mutually_exclusive_group(required=True)
    smoke_selection.add_argument("--models", nargs="+")
    smoke_selection.add_argument("--families", nargs="+")
    smoke_parser.add_argument("--epochs", type=int, default=1)
    smoke_parser.add_argument(
        "--device", choices=("cpu", "cuda", "auto"), default="cpu"
    )
    smoke_parser.add_argument("--output-dir", default="runs/moleculenet_smoke")
    smoke_parser.set_defaults(handler=_moleculenet_smoke)

    return parser


def _missing_config(args: argparse.Namespace, *, command: str) -> int:
    """Report a missing experiment configuration."""
    print(
        f"{command} error: config file does not exist: {args.config}", file=sys.stderr
    )
    return 2


def _train(args: argparse.Namespace) -> int:
    """Load a resolved config and execute the shared experiment runner."""
    from .config import ConfigError, load_config
    from .hooks import HookError, load_hook
    from .runner import run_experiments

    config_path = Path(args.config)
    if not config_path.exists():
        return _missing_config(args, command="Train")
    try:
        config = load_config(config_path)
        featurizer_spec = getattr(args, "featurizer", None)
        training_strategy_spec = getattr(args, "training_strategy", None)
        featurizer = (
            load_hook(featurizer_spec, option="--featurizer")
            if featurizer_spec
            else None
        )
        training_strategy = (
            load_hook(training_strategy_spec, option="--training-strategy")
            if training_strategy_spec
            else None
        )
        run_dirs = run_experiments(
            config,
            featurizer=featurizer,
            training_strategy=training_strategy,
        )
    except (ConfigError, HookError, ValueError, RuntimeError, OSError) as exc:
        print(f"Train error: {exc}", file=sys.stderr)
        return 2
    for run_dir in run_dirs:
        print(f"Completed: {run_dir}")
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    """Load one multi-model config and run its benchmark lifecycle."""

    from .config import ConfigError, load_config
    from .models.registration import register_builtin_models
    from .registry import resolve_benchmark_models
    from .runner import _validate_selected_overrides, run_benchmark

    config_path = Path(args.config)
    if not config_path.exists():
        return _missing_config(args, command="Benchmark")
    try:
        config = load_config(config_path)
        register_builtin_models()
        if args.families is not None:
            specs = resolve_benchmark_models(None, families=args.families)
            selected = {spec.name for spec in specs}
            config = replace(
                config,
                models=None,
                model_families=tuple(args.families),
                model_overrides=MappingProxyType(
                    {
                        name: override
                        for name, override in config.model_overrides.items()
                        if name in selected
                    }
                ),
            )
        else:
            specs = resolve_benchmark_models(
                config.models, families=config.model_families
            )
        _validate_selected_overrides(config, specs)
        if args.dry_run:
            from .run_preparation import _validate_tuning_config, preview_methods

            if getattr(args, "phase", "exploratory") == "tune":
                _validate_tuning_config(config, specs, None)
            print(
                json.dumps(
                    {
                        "families": config.model_families,
                        "models": [spec.name for spec in specs],
                        "methods": preview_methods(config, specs),
                    },
                    indent=2,
                )
            )
            return 0
        if getattr(args, "phase", "exploratory") == "tune":
            result = run_benchmark(config, phase="tune", resume=args.resume)
        else:
            result = run_benchmark(config)
    except (ConfigError, ValueError, RuntimeError, OSError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 2

    for run_dir in result.completed:
        print(f"Completed: {run_dir}")
    for failure in result.failed:
        print(
            "Failed: "
            f"model={failure.model_name} seed={failure.seed} stage={failure.stage} "
            f"{failure.error_type}: {failure.error_message}",
            file=sys.stderr,
        )
    if result.aggregate_path is not None:
        print(f"Aggregate: {result.aggregate_path}")
    return 1 if result.failed else 0


def _lock_selection(args: argparse.Namespace) -> int:
    from .selection import lock_selection

    try:
        path = lock_selection(args.run_root)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Selection error: {exc}", file=sys.stderr)
        return 2
    print(f"Locked selection: {path}")
    return 0


def _evaluate_locked(args: argparse.Namespace) -> int:
    from .locked_evaluation import evaluate_locked

    try:
        result = evaluate_locked(args.selection, resume=args.resume)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Locked evaluation error: {exc}", file=sys.stderr)
        return 2
    print(f"Completed: {result.completed}; failed: {result.failed}")
    print(f"Evaluation: {result.summary_path}")
    return 1 if result.failed else 0


def _validate_config(args: argparse.Namespace) -> int:
    """Validate a YAML config and print a concise result."""
    from .config import ConfigError, load_config

    try:
        config = load_config(Path(args.config))
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2
    print(
        f"Valid config: {args.config} "
        f"(experiment={config.experiment.name}, seeds={list(config.experiment.seeds)}, "
        f"targets={config.num_targets})"
    )
    return 0


def _describe_model(args: argparse.Namespace) -> int:
    """Print a model's runtime integration contract."""
    from .methods import runtime_spec, select_method_profile
    from .models.registration import register_builtin_models
    from .registry import RegistryError, get_model_spec

    try:
        # Normal package import stays lightweight; architecture modules are only
        # imported when a user explicitly asks to inspect a model.
        register_builtin_models()
        spec = select_method_profile(get_model_spec(args.model), args.profile)
        if spec.selected_profile is not None:
            spec = runtime_spec(spec, spec.default_parameters)
    except RegistryError as exc:
        print(f"Model description error: {exc}", file=sys.stderr)
        return 2

    description = _runtime_model_contract(spec)
    if args.output_format == "json":
        print(json.dumps(description, indent=2, sort_keys=True))
    else:
        print(_format_model_description(description))
    return 0


def _moleculenet_smoke(args: argparse.Namespace) -> int:
    """Run the small all-schema compatibility matrix."""
    from .moleculenet_smoke import MoleculeNetSmokeError, run_moleculenet_smoke

    try:
        model_names = args.models
        if args.families is not None:
            from .models.registration import register_builtin_models
            from .registry import resolve_benchmark_models

            register_builtin_models()
            model_names = [
                spec.name
                for spec in resolve_benchmark_models(None, families=args.families)
            ]
        result = run_moleculenet_smoke(
            args.output_dir,
            epochs=args.epochs,
            device=args.device,
            model_names=model_names,
        )
    except (MoleculeNetSmokeError, ValueError, RuntimeError, OSError) as exc:
        print(f"MoleculeNet smoke error: {exc}", file=sys.stderr)
        return 2
    print(f"Passed: {result.passed}; failed: {result.failed}")
    print(f"Report: {result.report_path}")
    print(f"Summary: {result.summary_path}")
    return 1 if result.failed else 0


def _list_families(args: argparse.Namespace) -> int:
    from .taxonomy import MODEL_FAMILIES

    print("\n".join(MODEL_FAMILIES))
    return 0


def _list_models(args: argparse.Namespace) -> int:
    from .models.registration import register_builtin_models
    from .registry import RegistryError, available_models, resolve_benchmark_models

    try:
        register_builtin_models()
        specs = resolve_benchmark_models(available_models(), families=args.families)
    except RegistryError as exc:
        print(f"Model selection error: {exc}", file=sys.stderr)
        return 2
    if args.output_format == "json":
        print(json.dumps([_runtime_model_contract(spec) for spec in specs], indent=2))
    else:
        for spec in specs:
            labels = ", ".join(spec.taxonomy.families) if spec.taxonomy else "UNKNOWN"
            print(f"{spec.name}: {labels}")
    return 0


def _runtime_model_contract(spec: ModelSpec) -> dict[str, object]:
    """Convert runtime registry metadata to a stable CLI-friendly mapping."""
    from .methods import describe_method

    return {
        "method": describe_method(spec),
        "name": spec.name,
        "required_batch_fields": list(spec.required_batch_fields),
        "optional_batch_fields": list(spec.optional_batch_fields),
        "graph_transform_name": spec.graph_transform_name,
        "prediction_reducer_name": spec.prediction_reducer_name,
        "geometry_requirement": spec.geometry_requirement,
        "geometry_role": spec.geometry_role,
        "benchmark_enabled": spec.benchmark_enabled,
        "benchmark_order": spec.benchmark_order,
        "taxonomy": spec.taxonomy.as_dict() if spec.taxonomy else None,
    }


def _format_model_description(description: dict[str, object]) -> str:
    """Render one runtime contract in a concise, stable text layout."""
    lines = [f"Model: {description['name']}"]
    method = description["method"]
    if isinstance(method, dict):
        lines.append(f"Profile: {method['profile_id']}")
        lines.append(
            "Available profiles: " + _format_inline_items(method["available_profiles"])
        )
        if method["preset"] is not None:
            lines.append(f"Objective: {method['objective_id']}")
            lines.append(f"Target execution: {method['target_execution']}")
            lines.append("Preset: " + json.dumps(method["preset"], sort_keys=True))
    lines.append(
        "Required batch fields: "
        + _format_inline_items(description["required_batch_fields"])
    )
    lines.append(
        "Optional batch fields: "
        + _format_inline_items(description["optional_batch_fields"])
    )
    lines.append(
        "Graph transform: "
        + _format_optional_value(description["graph_transform_name"])
    )
    lines.append(f"Prediction reducer: {description['prediction_reducer_name']}")
    lines.append(f"Geometry requirement: {description['geometry_requirement']}")
    lines.append(f"Geometry role: {description['geometry_role']}")
    benchmark_enabled = description["benchmark_enabled"]
    if not isinstance(benchmark_enabled, bool):
        raise TypeError("benchmark_enabled must be a boolean")
    lines.append(f"Benchmark enabled: {str(benchmark_enabled).lower()}")
    lines.append(f"Benchmark order: {description['benchmark_order']}")
    taxonomy = description["taxonomy"]
    if isinstance(taxonomy, dict):
        for axis in ("families", "propagation", "structure", "representation", "scope"):
            lines.append(f"{axis.title()}: {_format_inline_items(taxonomy[axis])}")
        if taxonomy["notes"]:
            lines.append(f"Taxonomy notes: {taxonomy['notes']}")
    return "\n".join(lines)


def _format_inline_items(values: object) -> str:
    """Render an item list without leaking Python list syntax into text output."""
    if not isinstance(values, list) or not values:
        return "<none>"
    return ", ".join(str(value) for value in values)


def _format_optional_value(value: object) -> str:
    """Render absent optional runtime fields consistently."""
    return "<none>" if value is None else str(value)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    try:
        return int(handler(args))
    except Exception:
        logger.exception("Unexpected error")
        return 1
