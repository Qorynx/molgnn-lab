"""Versioned descriptions of executable methods, separate from taxonomy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from .config import ResolvedConfig
from .method_profiles import LEGACY_PROFILE, profile_value
from .objectives import LEGACY_OBJECTIVE, TrainingObjective
from .provenance import content_hash
from .registry import ModelSpec, RegistryError, get_model_spec, resolve_initialization


def select_method_profile(spec: ModelSpec, name: str) -> ModelSpec:
    if spec.selected_profile is not None:
        spec = get_model_spec(spec.name)
    if name == LEGACY_PROFILE:
        return spec
    profile = next((item for item in spec.profiles if item.name == name), None)
    if profile is None:
        available = ", ".join((LEGACY_PROFILE, *(item.name for item in spec.profiles)))
        raise RegistryError(
            f"Unknown profile '{name}' for {spec.name}; available: {available}"
        )
    return replace(
        spec,
        selected_profile=profile,
        batch_dependent=profile.batch_dependent,
        factory=profile.factory or spec.factory,
        default_parameters={
            **(spec.default_parameters if profile.factory is None else {}),
            **profile_value(profile.parameters),
        },
        required_batch_fields=profile.required_fields,
        optional_batch_fields=tuple(
            field
            for field in spec.optional_batch_fields
            if field not in profile.required_fields
        ),
        graph_transform_name=profile.graph_transform,
        transform_output_fields=tuple(
            field
            for field in profile.required_fields
            if profile.graph_transform and field not in {"edge_index", "batch", "ptr"}
        ),
    )


def runtime_spec(spec: ModelSpec, parameters: Mapping[str, object]) -> ModelSpec:
    """Resolve any input and batch assumptions that depend on the selected encoder."""
    geometry = spec.geometry_requirement
    resolve_geometry = getattr(spec.factory, "uses_geometry", None)
    if resolve_geometry is not None:
        geometry = "required" if resolve_geometry(parameters) else "none"
    coupling = getattr(spec.factory, "depends_on_batch", None)
    return replace(
        spec,
        geometry_requirement=geometry,
        geometry_role=getattr(spec.factory, "geometry_role", spec.geometry_role),
        batch_dependent=spec.batch_dependent
        if coupling is None
        else coupling(parameters),
    )


def optimization_task(spec: ModelSpec, config: ResolvedConfig) -> dict[str, object]:
    """Preserve source loss and implicit scaling while metrics use the shared task."""
    profile = spec.selected_profile
    task = config.task
    scaling = task.target_scaling
    loss = task.loss
    if profile is not None:
        preset = profile.tasks[task.type]
        loss = preset["loss"]
        if not config.target_scaling_explicit:
            scaling = preset["target_scaling"]
    return {"type": task.type, "loss": loss, "target_scaling": scaling}


def describe_method(spec: ModelSpec) -> dict[str, object]:
    profile = spec.selected_profile
    fidelity = "legacy_unverified_or_adapted"
    if profile is not None:
        fidelity = (
            "source_port_shared_protocol"
            if profile.evidence == "PINNED_SOURCE_PRESET"
            else "adapted_source_components"
        )
    return {
        "architecture_id": spec.name,
        "profile_id": LEGACY_PROFILE if profile is None else profile.name,
        "available_profiles": [LEGACY_PROFILE, *(item.name for item in spec.profiles)],
        "fidelity": fidelity,
        "source_certified": False,
        "batch_dependent": spec.batch_dependent,
        "calibration_policy": getattr(spec.factory, "calibration_policy", None),
        "comparison_exclusions": list(profile.comparison_exclusions) if profile else [],
        "target_execution": "joint" if profile is None else profile.target_execution,
        "target_width": None if profile is None else profile.target_width,
        "dataset_sources": None if profile is None else list(profile.dataset_sources),
        "physical_target": None if profile is None else profile.physical_target,
        "observed_training_only": False
        if profile is None
        else profile.observed_training_only,
        "objective_id": (
            LEGACY_OBJECTIVE if profile is None else profile.objective
        ).name,
        "hyperparameters_verified": profile is not None
        and profile.evidence == "PINNED_SOURCE_PRESET",
        "hyperparameter_policy": "official_source_then_paper_then_documented_fallback",
        "hyperparameter_evidence": "UNKNOWN_LEGACY"
        if profile is None
        else profile.evidence,
        "preset": None
        if profile is None
        else {
            "parameters": profile_value(profile.parameters),
            "training": profile_value(profile.training),
            "tasks": profile_value(profile.tasks),
            "fixed_parameters": list(profile.fixed_parameters),
            "checkpoint_hashes": dict(profile.checkpoint_hashes),
        },
        "source": None if profile is None else profile.source,
        "source_files": {} if profile is None else dict(profile.source_files),
        "protocol_adaptations": []
        if profile is None
        else list(profile.protocol_adaptations),
        "representation": None if profile is None else profile.representation,
        "graph_transform": spec.graph_transform_name,
        "prediction_reducer": spec.prediction_reducer_name,
        "geometry_requirement": spec.geometry_requirement,
        "training_only_geometry": getattr(
            spec.factory, "training_only_geometry", False
        ),
        "required_batch_fields": list(spec.required_batch_fields),
    }


def resolve_method_manifest(
    spec: ModelSpec,
    parameters: Mapping[str, object],
    feature_schema: str,
    recipe: Mapping[str, object],
    *,
    objective_metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    initialization = resolve_initialization(spec, parameters)
    payload = {
        **describe_method(spec),
        "parameters": dict(parameters),
        "feature_schema": feature_schema,
        "initialization": initialization,
        "recipe": dict(recipe),
    }
    if objective_metadata is not None:
        payload["objective"] = dict(objective_metadata)
        payload["objective_id"] = objective_metadata["id"]
    if spec.selected_profile is not None:
        deviations = spec.selected_profile.deviations(
            parameters,
            recipe["training"],
            recipe.get("optimization_task", recipe["task"]),
        )
        for component in ("optimizer", "scheduler"):
            if str(recipe.get(component, "")).startswith("UNKNOWN_"):
                deviations[f"execution.{component}"] = {
                    "source": spec.selected_profile.training.get(component, "UNKNOWN"),
                    "effective": recipe[component],
                }
        payload["source_deviations"] = deviations
        payload["source_preset_unchanged"] = not deviations
        payload["hyperparameters_verified"] = (
            payload["hyperparameters_verified"] and not deviations
        )
        payload["shared_protocol"] = [
            "dataset",
            "partitions",
            "training_seeds",
            "validation_selection",
            "evaluation",
        ]
    return {"method_id": content_hash(payload), **payload}


def fit_method_objective(
    spec: ModelSpec, support: Mapping[str, object]
) -> TrainingObjective:
    definition = (
        LEGACY_OBJECTIVE
        if spec.selected_profile is None
        else spec.selected_profile.objective
    )
    objective = definition.fit(support)
    if objective.metadata()["id"] != definition.name:
        raise RegistryError(
            "Fitted objective identity differs from the registered method"
        )
    return objective
