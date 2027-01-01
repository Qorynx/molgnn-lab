"""Validate complete, ordered bundles of independently selected target runs."""

from pathlib import Path

from .provenance import ProvenanceError, content_hash, file_hash, read_json_object


def is_target_bundle(manifest: dict[str, object]) -> bool:
    return (
        manifest["method"].get("target_execution") == "independent"
        and len(manifest["config"]["data"]["target_columns"]) > 1
    )


def target_entries(
    directory: Path, manifest: dict[str, object]
) -> list[dict[str, object]]:
    if not is_target_bundle(manifest):
        raise ProvenanceError("Run is not an independent-target bundle")
    bundle = read_json_object(directory / "target_runs.json")
    payload = {key: value for key, value in bundle.items() if key != "bundle_id"}
    if bundle.get("schema_version") != 1 or bundle.get("bundle_id") != content_hash(
        payload
    ):
        raise ProvenanceError("Independent-target bundle identity/schema mismatch")
    names = manifest["config"]["data"]["target_columns"]
    entries = bundle.get("targets")
    if not isinstance(entries, list) or len(entries) != len(names):
        raise ProvenanceError("Independent-target bundle is incomplete")
    for index, (name, entry) in enumerate(zip(names, entries, strict=True)):
        expected = f"targets/target_{index:04d}/seed_{manifest['training_seed']:03d}"
        if (
            entry.get("target") != name
            or entry.get("target_index") != index
            or entry.get("directory") != expected
        ):
            raise ProvenanceError(
                "Independent-target order/path differs from the declared target schema"
            )
        child_path = (directory / expected).resolve()
        if not child_path.is_relative_to(directory.resolve()):
            raise ProvenanceError("Independent-target artifact escapes its parent run")
        child = read_json_object(child_path / "run_manifest.json")
        _validate_child(child, manifest, entry)
        if read_json_object(child_path / "status.json").get("status") != "completed":
            raise ProvenanceError(f"Independent target has not completed: {name}")
        if file_hash(child_path / "best.ckpt") != entry.get("checkpoint_sha256"):
            raise ProvenanceError(f"Independent target checkpoint changed: {name}")
    return entries


def _validate_child(
    child: dict[str, object], parent: dict[str, object], entry: dict[str, object]
) -> None:
    payload = {key: value for key, value in child.items() if key != "run_id"}
    if child.get("run_id") != content_hash(payload) or child.get("run_id") != entry.get(
        "run_id"
    ):
        raise ProvenanceError("Independent target run identity mismatch")
    for key in (
        "runtime",
        "phase",
        "dataset_release_id",
        "partition_id",
        "training_seed",
    ):
        if child[key] != parent[key]:
            raise ProvenanceError(f"Independent target differs from shared {key}")
    for key in ("architecture_id", "profile_id", "parameters", "recipe"):
        if child["method"][key] != parent["method"][key]:
            raise ProvenanceError(
                f"Independent target method differs from parent {key}"
            )
    if child["config"]["data"]["target_columns"] != [entry["target"]]:
        raise ProvenanceError("Independent target config selects the wrong column")
    projection = child["config"].get("target_projection")
    if projection != {
        "index": entry["target_index"],
        "name": entry["target"],
        "parent_targets": parent["config"]["data"]["target_columns"],
    }:
        raise ProvenanceError(
            "Independent target projection differs from the parent schema"
        )
