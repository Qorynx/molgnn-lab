"""Dataset and partition contracts for the benchmark lifecycle."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import torch
from rdkit import Chem

from .config import ResolvedConfig
from .dataset import MolecularDataset
from .provenance import ProvenanceError, content_hash

IDENTITY_POLICY = "canonical_isomeric_smiles_no_atom_maps_v1"
COMPLEX_IDENTITY_POLICY = "canonical_isomeric_ligand_and_pocket_sha256_v1"


def _entity_record(sample, source: str) -> dict[str, object]:
    sample_id = int(sample.sample_id.item())
    molecule = Chem.MolFromSmiles(sample.smiles)
    if molecule is None:
        raise ProvenanceError(f"Invalid identity SMILES at sample {sample_id}")
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    identity = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    if source == "pdbbind_complex":
        pair = {"ligand": identity, "pocket_sha256": sample.pocket_sha256}
        return {
            "sample_id": sample_id,
            "entity_id": content_hash(pair),
            "complex_id": sample.complex_id,
            **pair,
        }
    return {"sample_id": sample_id, "entity_id": identity}


def dataset_manifest(
    config: ResolvedConfig,
    dataset: MolecularDataset,
    metadata: Mapping[str, object],
) -> dict[str, object]:
    source = config.data.source
    records = []
    entities: dict[str, list[int]] = {}
    mask_hash = hashlib.sha256()
    for sample in dataset:
        record = _entity_record(sample, source)
        records.append(record)
        entities.setdefault(record["entity_id"], []).append(record["sample_id"])
        mask_hash.update(sample.y_mask.cpu().numpy().tobytes())
    retained = {record["sample_id"] for record in records}
    if len(retained) != len(records):
        raise ProvenanceError("Dataset sample IDs must be unique")
    excluded = []
    if source in {"csv_smiles", "pdbbind_complex"}:
        reason = "invalid_smiles" if source == "csv_smiles" else "invalid_complex"
        excluded = [
            {"sample_id": index, "reason": reason}
            for index in range(metadata["dataset_summary"]["source_rows"])
            if index not in retained
        ]
    payload = {
        "source": config.data.source,
        "raw_fingerprint": metadata["dataset_fingerprint"],
        "target_order": list(config.data.target_columns),
        "task_type": config.task.type,
        "invalid_smiles_policy": config.data.invalid_smiles,
        "identity_policy": COMPLEX_IDENTITY_POLICY
        if source == "pdbbind_complex"
        else IDENTITY_POLICY,
        "excluded_records": excluded,
        "label_mask_sha256": mask_hash.hexdigest(),
        "duplicate_policy": "retain_records_report_train_conflicts_reject_tune_overlap",
        "duplicate_entities": {
            entity: ids for entity, ids in entities.items() if len(ids) > 1
        },
        "records": records,
    }
    return {"release_id": content_hash(payload), **payload}


def partition_manifest(
    release: Mapping[str, object],
    rows: Sequence[Mapping[str, object]],
    *,
    reject_overlap: bool,
    order: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, object]:
    records = release["records"]
    if not isinstance(records, list):
        raise ProvenanceError("Dataset release records must be a list")
    assignments = {}
    seen = set()
    for row in rows:
        index = row["dataset_index"]
        if (
            not 0 <= index < len(records)
            or index in seen
            or records[index]["sample_id"] != row["sample_id"]
        ):
            raise ProvenanceError("Partition record differs from the dataset release")
        seen.add(index)
        record = records[index]
        entity = record["entity_id"]
        if entity is not None:
            assignments.setdefault(entity, set()).add(row["split"])
        if "complex_id" in record:
            assignments.setdefault(f"complex:{record['complex_id']}", set()).add(
                row["split"]
            )
    if len(seen) != len(records):
        raise ProvenanceError("Partition does not cover the dataset release")
    overlaps = {
        entity: sorted(partitions)
        for entity, partitions in assignments.items()
        if len(partitions) > 1
    }
    if reject_overlap and overlaps:
        raise ProvenanceError(
            f"Chemical identity overlap across partitions: {len(overlaps)} entities. "
            "Declare a disjoint cohort/split before tuning; no rows were removed."
        )
    payload = {"release_id": release["release_id"], "assignments": list(rows)}
    if order is not None:
        for name in ("train", "validation", "test"):
            expected = sorted(
                row["dataset_index"] for row in rows if row["split"] == name
            )
            if sorted(order[name]) != expected:
                raise ProvenanceError(
                    f"Frozen {name} order does not match its assignments"
                )
        payload["order"] = {name: list(indices) for name, indices in order.items()}
    return {
        "partition_id": content_hash(payload),
        **payload,
        "identity_overlap": overlaps,
        "identity_check": "checked"
        if release["identity_policy"] != "UNKNOWN"
        else "UNKNOWN",
    }


def _training_conflicts(
    dataset: MolecularDataset,
    indices: Sequence[int],
    release: Mapping[str, object],
    width: int,
) -> torch.Tensor:
    """Count entities having multiple distinct observed values for each training target."""
    conflicts = torch.zeros(width, dtype=torch.long)
    duplicates = release["duplicate_entities"]
    if not duplicates:
        return conflicts
    groups: dict[str, list[int]] = {}
    for index in indices:
        entity = release["records"][index]["entity_id"]
        if entity in duplicates:
            groups.setdefault(entity, []).append(index)
    for members in groups.values():
        if len(members) < 2:
            continue
        labels = torch.cat([dataset[index].y for index in members])
        mask = torch.cat([dataset[index].y_mask for index in members])
        low = labels.masked_fill(~mask, torch.inf).amin(dim=0)
        high = labels.masked_fill(~mask, -torch.inf).amax(dim=0)
        conflicts += high > low
    return conflicts


def training_support(
    dataset: MolecularDataset,
    indices: Sequence[int],
    config: ResolvedConfig,
    *,
    release: Mapping[str, object],
    require_supported: bool,
) -> dict[str, object]:
    conflicts = _training_conflicts(dataset, indices, release, config.num_targets)
    counts = torch.zeros(config.num_targets, dtype=torch.long)
    positives = torch.zeros_like(counts)
    for index in indices:
        sample = dataset[index]
        counts += sample.y_mask[0].long()
        positives += (sample.y_mask[0] & (sample.y[0] == 1)).long()
    support = {}
    for target_index, name in enumerate(config.data.target_columns):
        count = int(counts[target_index])
        supported = count > 0
        if config.task.type == "binary_classification":
            supported = 0 < int(positives[target_index]) < count
        support[name] = {
            "observed_train_labels": count,
            "supported": supported,
            "conflicting_train_entities": int(conflicts[target_index]),
        }
        if config.task.type == "binary_classification":
            support[name]["negative_train_labels"] = count - int(
                positives[target_index]
            )
            support[name]["positive_train_labels"] = int(positives[target_index])
        if require_supported and not supported:
            raise ProvenanceError(
                f"Target {name!r} lacks training-label support for {config.task.type}"
            )
    return support
