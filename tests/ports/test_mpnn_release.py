"""Dense-to-sparse equivalence with asymmetric edges, padding and gradients."""

from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from molgnn.data import MolecularData
from molgnn.featurizer import featurize_mol, featurize_smiles
from molgnn.models.mpnn_2017.profiles import MPNN_BOND_PROFILE, MPNN_DISTANCE_PROFILE
from molgnn.transforms.mpnn_qm9 import add_mpnn_qm9


def _copy_weights(model, weights):
    state = {
        "message_function.incoming_weights": torch.tensor(
            weights["GGNNMsgPass/adjacency_weights_in"]
        ),
        "message_function.outgoing_weights": torch.tensor(
            weights["GGNNMsgPass/adjacency_weights_out"]
        ),
        "message_function.message_bias": torch.tensor(
            weights["GGNNMsgPass/message_bias"]
        ),
    }
    for gate, suffix in (("update", "_z"), ("reset", "_r"), ("candidate", "")):
        for channel, letter in (("message", "w"), ("state", "u")):
            state[f"update_function.{channel}_{gate}.weight"] = torch.tensor(
                weights[f"GRUUpdate/GRU_{letter}{suffix}"]
            ).T
    for name, letter in (("gate", "i"), ("value", "j")):
        for layer, keys in (
            ("hidden_layers.0", ("W0", "b0")),
            ("output_layer", ("output_W", "output_b")),
        ):
            prefix = f"graph_readout.{name}_network.{layer}"
            state[prefix + ".weight"] = torch.tensor(
                weights[f"GraphLevelOutput/{letter}_feedforward/{keys[0]}"]
            ).T
            state[prefix + ".bias"] = torch.tensor(
                weights[f"GraphLevelOutput/{letter}_feedforward/{keys[1]}"]
            )
    model.load_state_dict(state, strict=True)


def _batch(model, weights):
    samples = []
    for mask, adjacency, atoms in zip(
        weights["mask"], weights["adjacency"], weights["atoms"], strict=True
    ):
        target, source = np.nonzero(adjacency)
        sample = MolecularData(
            num_nodes=int(mask.sum()), mpnn_qm9_x=torch.tensor(atoms[mask])
        )
        sample[model.edge_index_field] = torch.tensor(
            np.stack([source, target]), dtype=torch.long
        )
        sample[model.edge_type_field] = torch.tensor(
            adjacency[target, source] - 1, dtype=torch.long
        )
        samples.append(sample)
    return Batch.from_data_list(samples)


def test_ggnn_masked_tensorflow_parity(legacy_source, tf_snapshot, tmp_path):
    root = legacy_source("mpnn", MPNN_BOND_PROFILE)
    tf_snapshot(Path(__file__).with_name("mpnn_oracle.py"), root, tmp_path)
    for relations, profile in ((4, MPNN_BOND_PROFILE), (14, MPNN_DISTANCE_PROFILE)):
        model = profile.factory(num_targets=1, **profile.parameters)
        with np.load(tmp_path / f"mpnn_{relations}.npz") as oracle:
            _copy_weights(model, oracle)
            batch = _batch(model, oracle)
            batch.mpnn_qm9_x.requires_grad_()
            result = model(batch)
            torch.testing.assert_close(
                result, torch.tensor(oracle["prediction"]), rtol=1e-5, atol=1e-6
            )
            result.sum().backward()
            expected = torch.tensor(oracle["gradient"][oracle["mask"]])
            torch.testing.assert_close(
                batch.mpnn_qm9_x.grad, expected, rtol=1e-5, atol=1e-6
            )


def test_gilmer_atom_table_and_distance_bins():
    sample = featurize_smiles("CCO", targets=[1.0], target_mask=[True], sample_id=0)
    sample.pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    bond = add_mpnn_qm9(sample, distance=False)
    distance = add_mpnn_qm9(sample, distance=True)
    torch.testing.assert_close(distance.mpnn_qm9_x, bond.mpnn_qm9_x)
    assert bond.mpnn_qm9_x.shape == (3, 13)
    assert bond.mpnn_qm9_x[2].tolist() == [0, 0, 0, 1, 0, 8, 1, 1, 0, 0, 0, 1, 1]
    assert bond.mpnn_qm9_x[:, 12].tolist() == [3, 2, 1]
    assert "mpnn_3d_edge_index" not in bond
    assert distance.mpnn_3d_edge_type.tolist() == [0, 4, 0, 0, 4, 0]
    assert "mpnn_qm9_x" not in sample


def test_qm9_sdf_atom_order_survives_canonical_smiles():
    molecule = Chem.AddHs(Chem.MolFromSmiles("OCC"))
    sample = featurize_mol(
        molecule, smiles="CCO", targets=[1.0], target_mask=[True], sample_id=0
    )
    sample.source_mol_hex = molecule.ToBinary().hex()
    sample.atomic_number = torch.tensor(
        [atom.GetAtomicNum() for atom in molecule.GetAtoms()]
    )
    sample.pos = torch.randn(molecule.GetNumAtoms(), 3)
    data = add_mpnn_qm9(sample, distance=True)
    assert data.mpnn_qm9_x[:, 5].long().tolist() == sample.atomic_number.tolist()
    assert data.mpnn_qm9_x[:3, -1].tolist() == [1, 2, 3]
