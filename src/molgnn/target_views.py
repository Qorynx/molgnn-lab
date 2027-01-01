"""Project target axes while keeping shared molecular identities and partitions."""

from copy import copy
from dataclasses import replace

from .artifacts import RunPaths
from .dataset import PreparedDataset
from .registry import ModelSpec
from .run_contracts import RunExecution, _SharedDatasetData
from .tasks import TargetScalerState


def independent_targets(spec: ModelSpec, target_count: int) -> bool:
    return (
        target_count > 1
        and spec.selected_profile is not None
        and spec.selected_profile.target_execution == "independent"
    )


def project_targets(dataset: PreparedDataset, index: int) -> PreparedDataset:
    samples = []
    for original in dataset.samples:
        if original is None:
            samples.append(None)
            continue
        sample = copy(original)
        sample.y = original.y[:, index : index + 1].clone()
        sample.y_mask = original.y_mask[:, index : index + 1].clone()
        if sample.y.shape[1] != 1:
            raise ValueError("Target index is outside the dataset schema")
        samples.append(sample)
    return PreparedDataset(tuple(samples))


def project_shared(
    shared: _SharedDatasetData, index: int, names: tuple[str, ...]
) -> _SharedDatasetData:
    return replace(
        shared,
        context=replace(shared.context, num_targets=1),
        metadata={
            **shared.metadata,
            "target_projection": {
                "index": index,
                "name": names[index],
                "parent_targets": list(names),
            },
        },
    )


def project_run(run: RunExecution, index: int) -> RunExecution:
    names = run.config.data.target_columns
    paths = RunPaths.create(
        run.paths.seed_dir / "targets", f"target_{index:04d}", run.resolved_run.seed
    )
    scaler = run.seed_split.scaler
    if scaler is not None:
        scaler = TargetScalerState(
            scaler.mean[index : index + 1], scaler.scale[index : index + 1]
        )
    return replace(
        run,
        config=replace(
            run.config, data=replace(run.config.data, target_columns=(names[index],))
        ),
        paths=paths,
        prepared=project_targets(run.prepared, index),
        shared=project_shared(run.shared, index, names),
        seed_split=replace(
            run.seed_split,
            scaler=scaler,
            target_support={names[index]: run.seed_split.target_support[names[index]]},
        ),
    )


def training_indices(run: RunExecution) -> tuple[int, ...]:
    indices = run.seed_split.splits.train
    profile = run.model_spec.selected_profile
    if profile is not None and profile.observed_training_only:
        indices = tuple(
            index for index in indices if bool(run.prepared[index].y_mask.any())
        )
    if not indices:
        raise ValueError("The selected target has no observed training labels")
    return indices
