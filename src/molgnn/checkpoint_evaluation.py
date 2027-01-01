"""Evaluate saved scalar or joint checkpoints using the shared evaluator."""

from pathlib import Path

from torch_geometric.loader import DataLoader

from .checkpointing import load_checkpoint, restore_model
from .config import config_from_snapshot
from .dataset import PreparedDataset, prepare_model_samples
from .evaluator import EvaluationResult, evaluate
from .provenance import ProvenanceError, content_hash, read_json_object
from .registry import build_model, get_model_spec
from .run_contracts import _SharedDatasetData
from .tasks import TargetScalerState, build_task_adapter
from .trainer import resolve_device


def evaluate_checkpoint(
    directory: Path,
    shared: _SharedDatasetData,
    indices: tuple[int, ...],
    *,
    prepared: PreparedDataset | None = None,
) -> tuple[EvaluationResult, int]:
    from .run_preparation import _effective_graph_transform, _resolve_model_plan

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
