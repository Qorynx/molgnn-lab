"""Append-only model/seed receipts for interrupted development campaigns."""

from __future__ import annotations

import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .artifacts import write_json_atomic
from .provenance import ProvenanceError, content_hash, read_json_object
from .run_contracts import RunFailure
from .selection import _validate_run, artifact_path, run_file_hashes


def campaign_root(output: Path, name: str) -> Path:
    parent = output.expanduser().resolve()
    root = (parent / name).resolve()
    if root.parent != parent or not (root / "benchmark_plan.json").is_file():
        raise ProvenanceError(
            "Resume requires an existing benchmark plan in output_dir"
        )
    return root


def run_files_hash(root: Path, run: dict) -> str:
    return content_hash(run_file_hashes(root, run))


class TuningAttempts:
    """Resume at model/seed boundaries without changing an earlier attempt."""

    def __init__(self, root: Path, plan: dict, *, resume: bool):
        self.root = root
        self.plan = plan
        self.history: list[dict] = []
        self.completed: dict[tuple[str, int], Path] = {}
        self.failures: dict[tuple[str, int], RunFailure] = {}
        self.sessions = root / "attempts"
        rounds = sorted(self.sessions.glob("[0-9][0-9][0-9][0-9]"))
        if resume:
            self._restore(rounds)
        self.session = self.sessions / f"{len(rounds) + 1:04d}"
        self.session.mkdir(parents=True, exist_ok=False)
        self.output = self.session if resume else root

    def remaining(self, model: str, seeds: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(
            seed
            for seed in seeds
            if (model, seed) not in self.completed
            and (model, seed) not in self.failures
        )

    def record_costs(self, costs: dict) -> None:
        write_json_atomic(self.session / "preprocessing_seconds.json", costs)

    def total_costs(self) -> dict:
        totals = {"dataset": 0.0, "geometry": 0.0, "representations": {}}
        representations = totals["representations"]
        for path in sorted(self.sessions.glob("*/preprocessing_seconds.json")):
            costs = read_json_object(path)
            totals["dataset"] += costs["dataset"]
            totals["geometry"] += costs["geometry"]
            for model, seconds in costs["representations"].items():
                representations[model] = representations.get(model, 0.0) + seconds
        return totals

    def _restore(self, rounds: list[Path]) -> None:
        for folder in rounds:
            for path in sorted(folder.glob("receipts/*.start.json")):
                entry = read_json_object(path)
                if entry["plan_id"] != self.plan["plan_id"]:
                    raise ProvenanceError(
                        "Attempt belongs to a different benchmark plan"
                    )
                end = path.with_name(path.name.replace(".start.json", ".end.json"))
                directory = artifact_path(self.root, entry["directory"])
                if not end.exists():
                    self._recover_outcome(directory, end, entry)
                event = read_json_object(end)
                if event["attempt_id"] != content_hash(entry):
                    raise ProvenanceError("Attempt receipt identity changed")
                record = {**entry, **event}
                key = (entry["model"], entry["seed"])
                if key in self.completed or key in self.failures:
                    raise ProvenanceError("A finished model/seed has multiple attempts")
                if record["status"] == "completed":
                    _validate_run(self.root, entry, self.plan)
                    if run_files_hash(self.root, entry) != record["files_sha256"]:
                        raise ProvenanceError(
                            "Completed tuning artifacts changed before resume"
                        )
                    self.completed[key] = directory
                elif record["status"] == "failed":
                    self.failures[key] = RunFailure(**record["failure"])
                elif record["status"] != "interrupted":
                    raise ProvenanceError("Unknown attempt status")
                self.history.append(record)

    def _recover_outcome(self, directory: Path, end: Path, entry: dict) -> None:
        # A killed worker can leave a completed seed between status commit and receipt write.
        status_file = directory / "status.json"
        state = read_json_object(status_file) if status_file.is_file() else {}
        outcome = {
            "status": "interrupted",
            "seconds": None,
            "attempt_id": content_hash(entry),
        }
        if state.get("status") == "completed":
            _validate_run(self.root, entry, self.plan)
            outcome.update(
                status="completed", files_sha256=run_files_hash(self.root, entry)
            )
        elif state.get("status") == "failed":
            failure = RunFailure(
                entry["model"],
                entry["seed"],
                "run",
                state["error_type"],
                state["error_message"],
            )
            outcome.update(status="failed", failure=asdict(failure))
        write_json_atomic(end, outcome)

    def start(self, model: str, seed: int) -> None:
        directory = self.output / model / f"seed_{seed:03d}"
        self.receipt = self.session / "receipts" / f"{len(self.history):06d}"
        self.entry = {
            "plan_id": self.plan["plan_id"],
            "model": model,
            "seed": seed,
            "directory": directory.relative_to(self.root).as_posix(),
            "started_utc": datetime.now(UTC).isoformat(),
        }
        write_json_atomic(self.receipt.with_suffix(".start.json"), self.entry)
        self.started = time.perf_counter()

    def finish(self, status: str, failure: RunFailure | None = None) -> None:
        event = {
            "attempt_id": content_hash(self.entry),
            "status": status,
            "seconds": time.perf_counter() - self.started,
        }
        if failure is not None:
            event["failure"] = asdict(failure)
        if status == "completed":
            event["files_sha256"] = run_files_hash(self.root, self.entry)
        write_json_atomic(self.receipt.with_suffix(".end.json"), event)
        self.history.append({**self.entry, **event})
