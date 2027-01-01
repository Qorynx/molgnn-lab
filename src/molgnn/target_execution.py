"""Sequential fitting with one model, optimizer and selected checkpoint per target."""

import math
from pathlib import Path

from .provenance import content_hash, file_hash, read_json_object, write_json_once
from .run_contracts import RunExecution, RunnerError
from .target_evaluation import evaluate_target_bundle
from .target_views import project_run


def run_independent_targets(run: RunExecution) -> Path:
    from .execution import _run_model_seed, _write_run_metadata

    try:
        run.paths.mark_running()
        if run.training_strategy is not None:
            raise RunnerError(
                "Independent targets require the registered training lifecycle"
            )
        _write_run_metadata(
            run,
            {
                "id": "independent_target_objectives_v1",
                "fit_scope": "per_target_train",
                "child_objective_id": run.model_spec.selected_profile.objective.name,
            },
        )
        targets = []
        for index, name in enumerate(run.config.data.target_columns):
            child = project_run(run, index)
            directory = _run_model_seed(child, defer_test=True)
            manifest = read_json_object(directory / "run_manifest.json")
            targets.append(
                {
                    "target_index": index,
                    "target": name,
                    "directory": directory.relative_to(run.paths.seed_dir).as_posix(),
                    "run_id": manifest["run_id"],
                    "checkpoint_sha256": file_hash(directory / "best.ckpt"),
                }
            )
        payload = {
            "schema_version": 1,
            "seed_policy": "reset_shared_training_seed_per_target",
            "targets": targets,
        }
        write_json_once(
            run.paths.seed_dir / "target_runs.json",
            {"bundle_id": content_hash(payload), **payload},
        )
        _evaluate_selected_targets(run)
        run.paths.mark_completed()
        return run.paths.seed_dir
    except Exception as exc:
        run.paths.mark_failed(exc)
        raise


def _evaluate_selected_targets(run: RunExecution) -> None:
    validation, epochs = evaluate_target_bundle(
        run.paths.seed_dir,
        run.shared,
        run.seed_split.splits.validation,
        prepared=run.prepared,
    )
    monitor = run.config.training.monitor.removeprefix("val_")
    value = validation.loss if monitor == "loss" else validation.metrics[monitor]
    if not math.isfinite(value):
        raise RunnerError(
            f"Undefined validation monitor for the target bundle: {monitor}"
        )
    write_json_once(
        run.paths.seed_dir / "validation_result.json",
        {
            "checkpoint_epoch": None,
            "checkpoint_epochs": epochs,
            "target_execution": "independent",
            "monitor": value,
            "loss": validation.loss,
            "sample_count": validation.sample_count,
            **{
                name: metric if math.isfinite(metric) else None
                for name, metric in validation.metrics.items()
            },
        },
    )
    if run.shared.metadata["phase"] == "exploratory":
        test, _ = evaluate_target_bundle(
            run.paths.seed_dir,
            run.shared,
            run.seed_split.splits.test,
            prepared=run.prepared,
        )
        run.paths.write_test_history(
            {"loss": test.loss, **test.metrics}, sample_count=test.sample_count
        )
        run.paths.write_test_predictions(test)
