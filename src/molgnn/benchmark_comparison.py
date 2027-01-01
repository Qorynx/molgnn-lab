"""Matched test results within a frozen input, initialization and label cohort."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations

import torch

from .evaluator import EvaluationResult
from .provenance import ProvenanceError, content_hash
from .run_contracts import _SharedDatasetData


def comparison_domain(settings: Mapping, metadata: Mapping) -> dict[str, object]:
    geometry = metadata.get("geometry")
    if metadata["dataset_source"] == "pdbbind_complex":
        inputs = "protein_ligand_complex"
    elif settings["geometry_requirement"] == "none":
        inputs = "connectivity"
    elif not geometry:
        inputs = "geometry_unknown"
    elif not geometry["generated_count"]:
        inputs = "geometry_supplied"
    elif not geometry["native_count"]:
        inputs = "geometry_generated"
    else:
        inputs = "geometry_mixed"
    initialization = settings["initialization"]
    resource = initialization["regime"]
    if resource == "pretrained":
        resource = (
            "pinned_checkpoint"
            if initialization["pretrained_weights_verified"]
            else "other_checkpoint"
        )
    exclusions = list(settings.get("comparison_exclusions", ()))
    if settings["batch_dependent"]:
        exclusions.append("predictions_depend_on_batch_companions")
    if inputs in ("geometry_unknown", "geometry_mixed"):
        exclusions.append(inputs)
    training_inputs = inputs
    if settings.get("training_only_geometry"):
        inputs = "connectivity"
    return {
        "inputs": inputs,
        "training_inputs": training_inputs,
        "resources": resource,
        "pretraining_overlap": "not_applicable" if resource == "scratch" else "UNKNOWN",
        "exclusions": exclusions,
    }


def test_support(
    result: EvaluationResult,
    shared: _SharedDatasetData,
    indices: Sequence[int],
    targets: Sequence[str],
) -> dict:
    """Validate every prediction against the ordered source IDs and observed labels."""
    samples = [shared.dataset[index] for index in indices]
    sample_ids = [int(sample.sample_id.item()) for sample in samples]
    labels = torch.cat([sample.y for sample in samples]).cpu()
    mask = torch.cat([sample.y_mask for sample in samples]).cpu()
    if (
        result.sample_ids is None
        or result.sample_ids.tolist() != sample_ids
        or result.sample_count != len(samples)
        or result.valid_target_count != int(mask.sum())
        or result.mask is None
        or not torch.equal(result.mask, mask)
        or result.targets is None
        or not torch.equal(result.targets[mask], labels[mask])
        or result.predictions is None
        or result.predictions.shape != labels.shape
        or not torch.isfinite(result.predictions).all()
    ):
        raise ProvenanceError(
            "Prediction cohort, order, finite scores or observed targets differ from the locked data"
        )
    support = {}
    for offset, target in enumerate(targets):
        observed = labels[mask[:, offset], offset]
        entry = {"observed": len(observed)}
        if result.score_type == "probability":
            positive = int((observed == 1).sum())
            entry.update(
                positive=positive,
                negative=len(observed) - positive,
                auc_defined=0 < positive < len(observed),
            )
        support[target] = entry
    identity = {
        "target_order": list(targets),
        "score_type": result.score_type,
        "sample_ids": sample_ids,
        "masks": mask.tolist(),
        "observed": labels[mask].tolist(),
    }
    return {"support_id": content_hash(identity), "per_target": support}


def _paired_metrics(first: Mapping, second: Mapping, metrics: Sequence[str]) -> dict:
    differences = {}
    for metric in metrics:
        observations = []
        by_partition = defaultdict(list)
        for seed, left in first.items():
            right = second[seed]
            if (left["partition_id"], left["support_id"]) != (
                right["partition_id"],
                right["support_id"],
            ):
                raise ProvenanceError(
                    "Cannot pair different partitions, prediction orders or target support"
                )
            values = [item["metrics"].get(metric) for item in (left, right)]
            if any(value is None or not math.isfinite(value) for value in values):
                continue
            delta = values[0] - values[1]
            observations.append(
                {
                    "seed": seed,
                    "partition_id": left["partition_id"],
                    "difference": delta,
                }
            )
            by_partition[left["partition_id"]].append(delta)
        partition_means = [statistics.mean(values) for values in by_partition.values()]
        differences[metric] = {
            "matched": observations,
            "defined_seed_count": len(observations),
            "partition_count": len(by_partition),
            "mean_across_partitions": statistics.mean(partition_means)
            if partition_means
            else None,
            "std_across_partitions": statistics.stdev(partition_means)
            if len(partition_means) > 1
            else None,
        }
    return differences


def paired_comparisons(results: list[dict], plan: dict) -> dict:
    """Group by the actual resource contract. Exclude incomplete methods from paired comparisons."""
    completed = defaultdict(dict)
    for run in results:
        if run["status"] == "completed":
            completed[run["model"]][run["seed"]] = run
    groups = defaultdict(list)
    coverage = {}
    for model in plan["models"]:
        settings = plan["methods"][model]
        domain = settings["comparison"]
        reasons = list(domain["exclusions"])
        if set(completed[model]) != set(plan["seeds"]):
            reasons.append("incomplete_seed_set")
        if not reasons:
            groups[
                (domain["inputs"], domain["training_inputs"], domain["resources"])
            ].append(model)
        coverage[model] = {
            **domain,
            "profile_id": settings["profile_id"],
            "completed_seeds": list(completed[model]),
            "exclusions": reasons,
        }
    pairs = []
    metrics = plan["config"]["task"]["metrics"]
    targets = plan["dataset"]["target_order"]
    metric_keys = [f"{metric}/{target}" for target in targets for metric in metrics]
    for (inputs, training_inputs, resource), models in groups.items():
        for first, second in combinations(models, 2):
            pairs.append(
                {
                    "first": first,
                    "second": second,
                    "inputs": inputs,
                    "training_inputs": training_inputs,
                    "resources": resource,
                    "per_target": _paired_metrics(
                        completed[first], completed[second], metric_keys
                    ),
                    "macro": _paired_metrics(
                        completed[first], completed[second], metrics
                    ),
                }
            )
    return {
        "coverage": coverage,
        "pairs": pairs,
        "difference": "first_minus_second",
        "unit": "paired_training_seeds_within_partition",
        "aggregation": "equal_partition_weight_after_seed_mean",
        "metric_aggregation": "macro_over_defined_targets",
    }
