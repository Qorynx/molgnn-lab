"""Evaluate selected checkpoints and join independent predictions by sample ID."""

import math
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from .checkpointing import load_checkpoint, restore_model
from .config import config_from_snapshot
from .dataset import PreparedDataset, prepare_model_samples
from .evaluator import EvaluationResult, evaluate
from .metrics import binary_classification_metrics, regression_metrics
from .provenance import ProvenanceError, content_hash, read_json_object
from .registry import build_model, get_model_spec
from .run_contracts import _SharedDatasetData
from .run_preparation import _effective_graph_transform, _resolve_model_plan
from .target_bundle import target_entries
from .target_views import project_shared, project_targets
from .tasks import TargetScalerState, build_task_adapter
from .trainer import resolve_device


def evaluate_checkpoint(
    directory: Path,
    shared: _SharedDatasetData,
    indices: tuple[int, ...],
    *,
    prepared: PreparedDataset | None = None,
) -> tuple[EvaluationResult, int]:
    manifest = read_json_object(directory / "run_manifest.json")
    config = config_from_snapshot(manifest["config"])
    plan = _resolve_model_plan(
        config, get_model_spec(config.model.name), shared.context
    )
    if prepared is None:
        prepared = prepare_model_samples(
            shared.dataset,
            _effective_graph_transform(plan, shared.dataset),
            indices=indices,
        )
    model = build_model(plan.spec, plan.parameters, shared.context, restoring=True)
    checkpoint = load_checkpoint(
        directory / "best.ckpt",
        expected_feature_schema_version=shared.context.feature_schema_version,
    )
    if content_hash(checkpoint["resolved_config"]) != content_hash(manifest["config"]):
        raise ProvenanceError(
            "Selected checkpoint config does not match the run manifest"
        )
    restore_model(model, checkpoint)
    state = checkpoint["target_scaler_state"]
    scaler = None if state is None else TargetScalerState.from_dict(state)
    optimization = manifest["config"].get("optimization_task", {})
    adapter = build_task_adapter(
        config.task, scaler, training_target_scaling=optimization.get("target_scaling")
    )
    device = resolve_device(config.training.device)
    model.to(device)
    loader = DataLoader(
        [prepared[index] for index in indices],
        batch_size=config.training.batch_size,
        shuffle=False,
    )
    result = evaluate(
        model,
        loader,
        adapter,
        device,
        return_predictions=True,
        target_names=config.data.target_columns,
    )
    return result, checkpoint["epoch"] + 1


def combine_target_results(
    results: list[EvaluationResult], names: tuple[str, ...]
) -> EvaluationResult:
    if not results or len(results) != len(names):
        raise ProvenanceError("Independent-target evaluation has missing columns")
    first = results[0]
    for result in results:
        if (
            result.predictions is None
            or result.predictions.shape != (first.sample_count, 1)
            or result.smiles != first.smiles
            or result.score_type != first.score_type
            or not torch.equal(result.sample_ids, first.sample_ids)
        ):
            raise ProvenanceError(
                "Independent target prediction identities/shapes do not align"
            )
    predictions = torch.cat([result.predictions for result in results], dim=1)
    targets = torch.cat([result.targets for result in results], dim=1)
    mask = torch.cat([result.mask for result in results], dim=1)
    logits = torch.cat([result.logits for result in results], dim=1)
    count = sum(result.valid_target_count for result in results)
    loss = (
        sum(
            result.loss * result.valid_target_count
            for result in results
            if result.valid_target_count
        )
        / count
        if count
        else math.nan
    )
    classification = first.score_type == "probability"
    metrics = (
        binary_classification_metrics(logits, targets, mask, names)
        if classification
        else regression_metrics(predictions, targets, mask, names)
    )
    return EvaluationResult(
        loss=loss,
        metrics=metrics,
        sample_count=first.sample_count,
        valid_target_count=count,
        predictions=predictions,
        targets=targets,
        mask=mask,
        logits=logits,
        sample_ids=first.sample_ids,
        smiles=first.smiles,
        score_type=first.score_type,
        predicted_labels=(predictions >= 0.5).float() if classification else None,
    )


def evaluate_target_bundle(
    directory: Path,
    shared: _SharedDatasetData,
    indices: tuple[int, ...],
    *,
    prepared: PreparedDataset | None = None,
) -> tuple[EvaluationResult, dict[str, int]]:
    manifest = read_json_object(directory / "run_manifest.json")
    entries = target_entries(directory, manifest)
    config = config_from_snapshot(manifest["config"])
    if prepared is None:
        plan = _resolve_model_plan(
            config, get_model_spec(config.model.name), shared.context
        )
        prepared = prepare_model_samples(
            shared.dataset,
            _effective_graph_transform(plan, shared.dataset),
            indices=indices,
        )
    names = config.data.target_columns
    results, epochs = [], {}
    for entry in entries:
        index = entry["target_index"]
        result, epoch = evaluate_checkpoint(
            directory / entry["directory"],
            project_shared(shared, index, names),
            indices,
            prepared=project_targets(prepared, index),
        )
        results.append(result)
        epochs[names[index]] = epoch
    return combine_target_results(results, names), epochs
