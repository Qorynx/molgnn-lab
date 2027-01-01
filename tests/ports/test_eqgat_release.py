"""ATOM3D/LBA graph, weights, scalar/vector trajectories and derivatives."""

import sys
from types import SimpleNamespace

import pandas as pd
import torch
from release_components import definitions
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import radius_graph
from torch_geometric.nn.inits import reset

from molgnn.data import MolecularData
from molgnn.models.eqgat_2022.profiles import EQGAT_PROFILE
from molgnn.transforms.eqgat import add_eqgat_inputs


def _reference(root, source_module, monkeypatch):
    from eqgat.models.eqgat import EQGATGNN
    from eqgat.modules import DenseLayer, GatedEquivBlock
    from torch_scatter import scatter

    monkeypatch.setitem(
        sys.modules,
        "atom3d.util.graph",
        SimpleNamespace(mol_atoms=None, one_of_k_encoding_unk=None),
    )

    # torch_cluster materializes contiguous inputs. Pandas can expose column-major positions.
    def compatible_radius(pos, **kwargs):
        return radius_graph(pos.contiguous(), **kwargs)

    monkeypatch.setitem(
        sys.modules, "torch_cluster", SimpleNamespace(radius_graph=compatible_radius)
    )
    utilities = source_module(root / "experiments/utils.py", "lba_utils")
    model = definitions(
        root / "experiments/model.py",
        "BaseModel",
        torch=torch,
        nn=nn,
        F=F,
        reset=reset,
        EQGATGNN=EQGATGNN,
        DenseLayer=DenseLayer,
        GatedEquivBlock=GatedEquivBlock,
        scatter=scatter,
    )
    return model.BaseModel(
        num_elements=9,
        out_units=1,
        sdim=100,
        vdim=16,
        depth=3,
        r_cutoff=4.5,
        num_radial=32,
        dropout=0.0,
        use_norm=False,
    ), utilities.prot_graph_transform


def _copy_gate(block, source):
    block.vector_projection.load_state_dict(source.Wv0.state_dict())
    block.scalar_projection.load_state_dict(source.Ws.state_dict())
    if block.vector_output_projection is not None:
        block.vector_output_projection.load_state_dict(source.Wv1.state_dict())


def _map(original, local):
    local.atom_embedding.load_state_dict(original.init_embedding.state_dict())
    for layer, ref in zip(local.convs, original.gnn.convs, strict=True):
        torch.testing.assert_close(
            layer.rbf.frequency, ref.distance_expansion.frequency
        )
        layer.vector_projection.load_state_dict(ref.vector_net.state_dict())
        layer.edge_network.load_state_dict(ref.edge_net.state_dict())
        layer.scalar_projection.load_state_dict(ref.scalar_net.state_dict())
        _copy_gate(layer.update, ref.update_net)
    _copy_gate(local.scalarization, original.post_lin)
    local.output_network.load_state_dict(original.downstream.state_dict())


def _graphs(transform):
    positions = torch.randn(9, 3)
    positions[-1] = torch.tensor([5.5, 0.0, 0.0])
    atoms = pd.DataFrame(positions.numpy(), columns=["x", "y", "z"])
    atoms["element"] = ["H", "C", "N", "O", "F", "S", "CL", "P", "Br"]
    source = Batch.from_data_list([transform(atoms[:count]) for count in [9, 4]])
    numbers = torch.tensor([1, 6, 7, 8, 9, 16, 17, 15, 35])
    samples = [
        MolecularData(
            atomic_number=numbers[:count], pos=positions[:count], num_nodes=count
        )
        for count in [9, 4]
    ]
    local = Batch.from_data_list(
        [add_eqgat_inputs(sample, atom3d=True) for sample in samples]
    )
    torch.testing.assert_close(local.eqgat_edge_index, source.edge_index)
    return local, source


def _record(layers):
    values = []
    for layer in layers:
        layer.register_forward_hook(lambda module, args, out: values.append(out))
    return values


def test_lba_source_graph_updates_gradients(
    legacy_source, source_module, monkeypatch, pyg_extensions
):
    torch.manual_seed(333)
    root = legacy_source("eqgat", EQGAT_PROFILE)
    reference, transform = _reference(root, source_module, monkeypatch)
    model = EQGAT_PROFILE.factory(num_targets=1, **EQGAT_PROFILE.parameters)
    _map(reference, model)
    batch, other = _graphs(transform)
    torch.testing.assert_close(model.element_ids[batch.atomic_number], other.x)
    batch.pos.requires_grad_()
    other.pos.requires_grad_()
    saved = _record(reference.gnn.convs)
    actual = _record(model.convs)
    result = model(batch)
    expected = reference(other)
    for lhs, rhs in zip(actual, saved, strict=True):
        torch.testing.assert_close(lhs, rhs)
    torch.testing.assert_close(result, expected)
    expected.square().mean().backward()
    result.square().mean().backward()
    torch.testing.assert_close(batch.pos.grad, other.pos.grad)
    grads = [param.grad.clone() for param in model.parameters()]
    # Use the identical source->local mapping for all trainable gradients.
    with torch.no_grad():
        for param in reference.parameters():
            param.copy_(param.grad)
    _map(reference, model)
    for parameter, gradient in zip(model.parameters(), grads, strict=True):
        torch.testing.assert_close(gradient, parameter)


def test_cross_product_rotation_and_reflection():
    torch.manual_seed(405)
    model = EQGAT_PROFILE.factory(num_targets=1, **EQGAT_PROFILE.parameters)
    numbers = torch.tensor([6, 8, 1, 7, 16])
    positions = torch.randn(5, 3)
    sample = add_eqgat_inputs(
        MolecularData(pos=positions, atomic_number=numbers), atom3d=True
    )
    edges = sample.eqgat_edge_index
    baseline, vec = model._encode(numbers, positions, edges)
    rotation = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    scalar, vector = model._encode(numbers, positions @ rotation.T, edges)
    torch.testing.assert_close(scalar, baseline)
    torch.testing.assert_close(vector, rotation @ vec)
    mirror = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
    _, reflected = model._encode(numbers, positions @ mirror.T, edges)
    assert (reflected - mirror @ vec).abs().max() > 1e-6
