"""Stage and graph sampling checks against pretrain-gnns/chem."""

import random

import pytest
import torch
from torch_geometric.data import Batch, Data

from molgnn.featurizer import featurize_smiles
from molgnn.models.pretrain_gnns_2020.context import (
    build_context_pair_batch,
    cycle_index,
)
from molgnn.models.pretrain_gnns_2020.masking import build_attribute_mask_batch
from molgnn.models.pretrain_gnns_2020.pretraining import SourcePretrainingLifecycle
from molgnn.models.pretrain_gnns_2020.profiles import (
    PRETRAIN_GNNS_PROFILE,
    add_pretrain_gnns_native,
)


def _samples():
    return [
        add_pretrain_gnns_native(
            featurize_smiles(s, targets=[1.0], target_mask=[True], sample_id=i)
        )
        for i, s in enumerate(("CCCCOCCCCCC", "FCCOCCCOCCN"))
    ]


def test_pinned_mask_and_context(legacy_source, source_module):
    root = legacy_source("pretrain-gnns", PRETRAIN_GNNS_PROFILE) / "chem"
    source_module(root / "loader.py", "loader")
    source = source_module(root / "util.py")
    samples = _samples()
    seed = 27
    pairs = build_context_pair_batch(
        samples, k=2, csize=2, generator=random.Random(seed), source_order=True
    )
    masked = build_attribute_mask_batch(
        samples, mask_edge=True, generator=random.Random(seed)
    )
    for transform in (
        source.MaskAtom(119, 5, 0.15, True),
        source.ExtractSubstructureContextPair(2, 1, 3),
    ):
        transform_random = random.Random(seed)
        source.random = transform_random
        for index, sample in enumerate(samples):
            data = Data(
                x=sample.pretrain_gnns_atom_attr.clone(),
                edge_index=sample.edge_index.clone(),
                edge_attr=sample.pretrain_gnns_bond_attr.clone(),
            )
            reference = transform(data)
            if hasattr(reference, "masked_atom_indices"):
                graph = masked.batch_2d[index]
                assert torch.equal(graph.pretrain_gnns_atom_attr, reference.x)
                assert torch.equal(graph.pretrain_gnns_bond_attr, reference.edge_attr)
            else:
                assert torch.equal(pairs.batch_context[index].x, reference.x_context)
                assert torch.equal(
                    pairs.batch_substruct[index].x, reference.x_substruct
                )
                for name, block in (
                    ("context", pairs.batch_context),
                    ("substruct", pairs.batch_substruct),
                ):
                    assert torch.equal(
                        block[index].edge_index,
                        getattr(reference, f"edge_index_{name}"),
                    )
                    assert torch.equal(
                        block[index].edge_attr, getattr(reference, f"edge_attr_{name}")
                    )
                anchors = pairs.overlap_context_substruct_idx[
                    pairs.batch_overlapped_context == index
                ]
                assert torch.equal(
                    anchors - pairs.batch_context.ptr[index],
                    reference.overlap_context_substruct_idx,
                )
                center = (
                    pairs.center_substruct_idx[index] - pairs.batch_substruct.ptr[index]
                )
                assert center == reference.center_substruct_idx.item()
    assert cycle_index(4, 2).tolist() == [2, 3, 0, 1]
    with pytest.raises(ValueError, match="shift"):
        cycle_index(2, 3)


@pytest.mark.parametrize("stage", ["masking", "contextpred"])
def test_node_to_supervised(stage):
    lifecycle = SourcePretrainingLifecycle(
        num_layer=2, context_layers=2, emb_dim=8, num_supervised_tasks=2
    )
    samples = _samples()
    assert lifecycle.encoder.x_embedding2.num_embeddings == 3
    optimizer = lifecycle.optimizer(stage)
    if stage == "masking":
        view = build_attribute_mask_batch(samples, generator=random.Random(31))
        result = lifecycle.run_masking(view, optimizer)
    else:
        view = build_context_pair_batch(
            samples, k=2, csize=2, generator=random.Random(5), source_order=True
        )
        result = lifecycle.run_contextpred(view, optimizer)
    assert result["loss"] > 0
    assert lifecycle.stage == stage
    batch = Batch.from_data_list(samples)
    optimizer = lifecycle.optimizer("supervised")
    before = lifecycle.encoder.batch_norms[0].num_batches_tracked.clone()
    assert lifecycle.run_supervised(batch, torch.zeros(2, 2), optimizer)["skipped"]
    assert before == lifecycle.encoder.batch_norms[0].num_batches_tracked
    assert lifecycle.stage == stage
    result = lifecycle.run_supervised(
        batch, torch.tensor([[1.0, 0.0], [-1.0, 1.0]]), optimizer
    )
    assert result["valid_labels"] == 3
    exported = lifecycle.export_encoder()
    assert exported["metadata"]["node_stage"] == stage
    assert exported["metadata"]["stage"] == "supervised"
    assert set(exported["state_dict"]) == set(lifecycle.encoder.state_dict())
    with pytest.raises(ValueError, match="cannot run"):
        lifecycle.run_masking(build_attribute_mask_batch(samples), optimizer)
