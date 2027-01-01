"""DGL reference graph, overwrite semantics, GRUs and affinity regression."""

import sys
from types import ModuleType

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Batch

from molgnn.datasets.pdbbind import _complex_data
from molgnn.models.potentialnet_2018.profiles import (
    POTENTIALNET_DGL,
    AffinityMSE,
    ComplexPotentialNet,
)
from molgnn.tasks import RegressionTaskAdapter
from molgnn.transforms.base import TransformError
from molgnn.transforms.potentialnet import add_potentialnet_inputs


def _molecule(smiles, offset):
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(molecule, randomSeed=127) == 0
    molecule = Chem.RemoveHs(molecule)
    conf = molecule.GetConformer()
    for index, point in enumerate(conf.GetPositions()):
        conf.SetAtomPosition(index, point + np.array([offset, 0, 0]))
    return molecule


def _complex(sample_id, ligand_smiles, pocket_smiles):
    ligand = _molecule(ligand_smiles, 0)
    pocket = _molecule(pocket_smiles, 2.9)
    data, _ = _complex_data(
        ligand,
        pocket,
        targets=[2 + 3 * sample_id],
        target_mask=[True],
        sample_id=sample_id,
        complex_id=str(sample_id),
        strip_hydrogens=False,
    )
    return data, ligand, pocket


def _compare_graph(graph, indices, types):
    torch.testing.assert_close(indices, torch.stack(graph.edges()).long())
    relations = graph.edata["e"].long()
    torch.testing.assert_close(types, relations)


def test_complex_reference_contract():
    sample, _, _ = _complex(0, "c1ccccc1", "O=CNO")
    for field in ("ligand_mask", "pos"):
        incomplete = sample.clone()
        del incomplete[field]
        with pytest.raises(TransformError, match="ligand-pocket"):
            add_potentialnet_inputs(incomplete, dgl_reference=True)
    model = ComplexPotentialNet(44, 5, 1)
    with pytest.raises(ValueError, match="distinct"):
        model.fit_training_statistics([(sample, sample.y)])


def test_dgl_reference(legacy_source, dgl_reference, source_module, monkeypatch):
    source = legacy_source("dgl-lifesci", POTENTIALNET_DGL) / "python" / "dgllife"
    for name in ("_life", "_life.utils"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    for name in ("mol_to_graph", "featurizers"):
        source_module(source / "utils" / f"{name}.py", f"_life.utils.{name}")
    graphs = source_module(
        source / "utils/complex_to_graph.py", "_life.utils.complex_to_graph"
    )
    original = source_module(source / "model/model_zoo/potentialnet.py")
    samples = []
    reference = []
    for index, (ligand, pocket) in enumerate([("c1ccccc1", "O=CNO"), ("CCO", "CCN")]):
        data, first, second = _complex(index, ligand, pocket)
        sample = add_potentialnet_inputs(data, dgl_reference=True)
        samples.append(sample)
        covalent, spatial = graphs.PN_graph_construction_and_featurization(
            first,
            second,
            sample.pos[sample.ligand_mask].numpy(),
            sample.pos[~sample.ligand_mask].numpy(),
        )
        torch.testing.assert_close(sample.x, covalent.ndata["h"])
        _compare_graph(
            covalent,
            sample.potentialnet_bond_edge_index,
            sample.potentialnet_bond_edge_type,
        )
        _compare_graph(
            spatial,
            sample.potentialnet_stage2_edge_index,
            sample.potentialnet_stage2_edge_type,
        )
        reference.append((covalent, spatial))
    assert samples[0].potentialnet_bond_edge_type[:, 4].sum() == 12
    batch = Batch.from_data_list(samples)
    first, second = [
        dgl_reference.batch(stage) for stage in zip(*reference, strict=True)
    ]
    torch.manual_seed(68)
    oracle = original.PotentialNet(44, 48, 48, 48, 9, 2, 1, [48, 24], [0.25] * 3).eval()
    torch.manual_seed(68)
    model = ComplexPotentialNet(44, 5, 1, **POTENTIALNET_DGL.parameters).eval()
    for expected, actual in zip(oracle.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    stage_one = oracle.stage_1_model(first, first.ndata["h"])
    stage_two = oracle.stage_2_model(second, stage_one)
    local_one = model.stage1(
        batch.x, batch.potentialnet_bond_edge_index, batch.potentialnet_bond_edge_type
    )
    local_two = model.stage2(
        local_one,
        batch.potentialnet_stage2_edge_index,
        batch.potentialnet_stage2_edge_type,
    )
    torch.testing.assert_close(stage_one, local_one)
    torch.testing.assert_close(stage_two, local_two)
    model.fit_training_statistics((sample, sample.y) for sample in samples)
    output = model.forward_training(batch)
    prediction = oracle(first, second)
    torch.testing.assert_close(
        output.prediction, prediction * batch.y.std() + batch.y.mean()
    )
    expected = (prediction - (batch.y - batch.y.mean()) / batch.y.std()).square().mean()
    loss = AffinityMSE()(output, batch.y, batch.y_mask, RegressionTaskAdapter()).loss
    torch.testing.assert_close(loss, expected)
    expected.backward()
    loss.backward()
    for left, right in zip(oracle.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, atol=2e-6, rtol=2e-5)
    for module in (oracle, model):
        torch.optim.AdamW(module.parameters(), lr=0.01, weight_decay=1e-5).step()
    for left, right in zip(oracle.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=5e-6, rtol=2e-5)
    torch.testing.assert_close(
        model(batch),
        oracle(first, second) * batch.y.std() + batch.y.mean(),
        atol=2e-5,
        rtol=2e-5,
    )
