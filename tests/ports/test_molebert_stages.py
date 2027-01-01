"""Mole-BERT stage boundaries, source VQ/token oracles and TMCL gradient checks."""

import ast
import random
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from molgnn.featurizer import featurize_smiles
from molgnn.models.molebert_2023 import (
    GroupVectorQuantizer,
    SourcePretrainer,
    SourceTokenizer,
    save_tokenizer,
    source_mask_batch,
    train_pretraining_epoch,
    train_tokenizer_epoch,
)
from molgnn.models.molebert_2023.profiles import MOLEBERT_PROFILE, add_molebert_native
from molgnn.models.molebert_2023.source_pretraining import source_contrastive_loss
from molgnn.models.molebert_2023.tokenizer import tokenizer_reconstruction_loss


def _definition(path, name, **dependencies):
    """Run individual definitions without invoking legacy training CLI or tensorboardX."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) == name]
    assert len(tree.body) == 1
    scope = dict(torch=torch, nn=nn, F=F, **dependencies)
    exec(compile(tree, str(path), "exec"), scope)
    return scope[name]


@pytest.fixture
def source(legacy_source, scatter_compat, source_module):
    root = legacy_source("Mole-BERT", MOLEBERT_PROFILE)
    return SimpleNamespace(
        model=source_module(root / "model.py"),
        quantizer=_definition(root / "vqvae.py", "VectorQuantizer"),
        masker=_definition(root / "util.py", "MaskAtom", random=random),
        graphcl=_definition(root / "pretrain.py", "graphcl"),
    )


@pytest.fixture
def batch():
    return Batch.from_data_list(
        [
            add_molebert_native(
                featurize_smiles(
                    smiles, targets=[0.0], target_mask=[True], sample_id=index
                )
            )
            for index, smiles in enumerate(
                ("F[C@H](Cl)Br", "CCOC(=O)NCCC", "O=Nc1ccccc1", "[Na+]")
            )
        ]
    )


def test_group_ranges_and_gaps(source, batch):
    quantizer = SourceTokenizer(2, 16).quantizer
    reference = source.quantizer(16, 512, 0.25)
    reference.load_state_dict(quantizer.state_dict())
    atoms = batch.molebert_atom_attr
    values = torch.randn(batch.num_nodes, 16, requires_grad=True)
    indices = reference.get_code_indices(atoms, values)
    quantized, loss = reference(atoms, values)
    embeddings, actual_indices, actual_loss = quantizer(atoms, values)
    torch.testing.assert_close(actual_indices, indices)
    torch.testing.assert_close(embeddings, quantized)
    torch.testing.assert_close(actual_loss, loss)
    actual_loss.backward()
    loss.backward()
    torch.testing.assert_close(
        quantizer.embeddings.weight.grad, reference.embeddings.weight.grad
    )
    gaps = torch.tensor([377, 433, 488, 511])
    probe = torch.tensor([[5, 0], [6, 0], [7, 0], [8, 0]])
    nearest = quantizer.code_indices(probe, quantizer.embeddings(gaps))
    assert not torch.isin(nearest, gaps).any()


@pytest.mark.parametrize(
    "groups",
    [
        [(0, 128), (128, 512)],
        [(0, 0), (0, 128), (128, 256), (256, 512)],
        [(0, 1), (4, 6), (6, 9), (9, 512)],
    ],
)
def test_reject_ambiguous_codebooks(groups):
    with pytest.raises(ValueError):
        GroupVectorQuantizer(16, group_boundaries=groups)


def test_source_tokenizer_decoders(source, batch):
    with pytest.raises(TypeError, match="num_tokens"):
        source.model.DiscreteGNN(2, 16)
    model = SourceTokenizer(2, 16)
    encoder = source.model.DiscreteGNN(2, 16, 512)
    encoder.load_state_dict(model.encoder.state_dict())
    ref_quantizer = source.quantizer(16, 512, 0.25)
    ref_quantizer.load_state_dict(model.quantizer.state_dict())
    atoms, bonds, edges = (
        batch.molebert_atom_attr,
        batch.molebert_bond_attr,
        batch.edge_index,
    )
    embeddings = encoder(atoms, edges, bonds)
    quantized, loss = ref_quantizer(atoms, embeddings)
    actual = model(batch)
    for key, decoder, width, label in (
        ("atom_logits", model.decoder.atom, 119, atoms[:, 0]),
        ("chiral_logits", model.decoder.chiral, 4, atoms[:, 1]),
    ):
        reference = source.model.GNNDecoder(16, width)
        assert reference.load_state_dict(
            decoder.state_dict(), strict=False
        ).missing_keys == ["dec_token"]
        logits = reference(quantized, edges, bonds)
        torch.testing.assert_close(actual[key], logits)
        loss = loss + F.cross_entropy(logits, label)
    bond_decoder = source.model.GNNDecoder(16, 4, gnn_type="linear")
    bond_decoder.dec.load_state_dict(model.decoder.bond.state_dict())
    predicted = bond_decoder(quantized[edges[0]] + quantized[edges[1]], edges, bonds)
    torch.testing.assert_close(actual["bond_logits"], predicted)
    loss = loss + F.cross_entropy(predicted, bonds[:, 0])
    reconstruction = tokenizer_reconstruction_loss(
        actual, batch, mode=model.reconstruction_mode
    )
    torch.testing.assert_close(reconstruction, loss)
    reconstruction.backward()
    loss.backward()
    for name, param in encoder.named_parameters():
        torch.testing.assert_close(model.encoder.get_parameter(name).grad, param.grad)
    assert torch.equal(
        model.tokenize(batch), encoder.get_codebook_indices(atoms, edges, bonds)
    )


def test_directed_mask_and_contrast(source, batch):
    rng = random.Random(51)
    masked = source_mask_batch(batch, 0.30, rng=rng)
    masker = source.masker(119, 5, 0.30, True)
    state = random.getstate()
    try:
        random.seed(51)
        offset = 0
        for graph in batch.to_data_list():
            data = Data(
                x=graph.molebert_atom_attr.clone(),
                edge_index=graph.edge_index,
                edge_attr=graph.molebert_bond_attr.clone(),
            )
            expected = masker(data)
            indices = masked.masked_nodes
            local = (
                indices[(indices >= offset) & (indices < offset + graph.num_nodes)]
                - offset
            )
            assert torch.equal(local, expected.masked_atom_indices)
            torch.testing.assert_close(
                masked.batch.molebert_atom_attr[offset : offset + graph.num_nodes],
                expected.x,
            )
            offset += graph.num_nodes
    finally:
        random.setstate(state)
    assert (
        masked.batch.molebert_bond_attr[:, 0] == 5
    ).sum() == 2 * masked.masked_edges.numel()
    views = [
        torch.randn(4, 16, dtype=torch.float64, requires_grad=True) for _ in range(2)
    ]
    expected = source.graphcl.loss_cl(None, *views)
    actual = source_contrastive_loss(*views)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, views), torch.autograd.grad(expected, views)
    )


def test_repaired_stage_transition(tmp_path, batch):
    tokenizer = SourceTokenizer(2, 16)
    optimizer, schedule = tokenizer.optimization()
    assert train_tokenizer_epoch(tokenizer, [batch], optimizer) > 0
    schedule.step()
    assert (
        schedule.get_last_lr()[0]
        == schedule.get_last_lr()[2]
        < schedule.get_last_lr()[4]
    )
    path = tmp_path / "tokenizer.pt"
    save_tokenizer(tokenizer, path)
    frozen = SourceTokenizer.from_checkpoint(path)
    assert frozen.checkpoint_sha256
    model = SourcePretrainer(2, 16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    stats = frozen.encoder.batch_norms[0].num_batches_tracked.clone()
    assert train_pretraining_epoch(model, frozen, [batch], optimizer) > 0
    assert frozen.encoder.batch_norms[0].num_batches_tracked == stats + 1
    assert not any(param.grad is not None for param in frozen.parameters())
    assert all(
        param.grad is not None and param.grad.isfinite().all()
        for param in model.parameters()
    )
    assert model.encoder.batch_norms[0].num_batches_tracked == 3
