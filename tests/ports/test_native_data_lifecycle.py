"""Exercise both supplied-coordinate sources through the public benchmark workflow."""

import csv
import json

import pytest
import torch
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem

from molgnn.config import load_config
from molgnn.locked_evaluation import evaluate_locked
from molgnn.provenance import ProvenanceError
from molgnn.runner import run_benchmark
from molgnn.selection import lock_selection

_SMILES = (
    "OCC",
    "CCCN",
    "CCCO",
    "CCOC",
    "CCCF",
    "C1COCC1",
    "OC(C)C",
    "CCNCC",
    "COCCO",
    "FCCO",
)


def _structure(smiles, index):
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    molecule.SetProp("_Name", f"native-{index}")
    assert AllChem.EmbedMolecule(molecule, randomSeed=index + 11) == 0
    return molecule


def _qm9(folder):
    raw = folder / "raw"
    raw.mkdir()
    with Chem.SDWriter(str(raw / "gdb9.sdf")) as writer:
        for index, smiles in enumerate(_SMILES):
            writer.write(_structure(smiles, index))
    with (raw / "gdb9.sdf.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", *range(19)])
        for index in range(len(_SMILES)):
            writer.writerow([index, *[0.1 * (offset + index) for offset in range(19)]])
    (raw / "uncharacterized.txt").write_text("header\n" * 9 + "end\n", encoding="utf8")
    return {
        "source": "qm9",
        "path": str(folder),
        "split_seed": 43,
        "split_ratios": [0.6, 0.2, 0.2],
        "target_columns": ["gap"],
    }


def _complexes(folder):
    pocket = Chem.RemoveHs(_structure("C(=O)NC", 18))
    coordinates = pocket.GetConformer()
    for index, xyz in enumerate(coordinates.GetPositions()):
        coordinates.SetAtomPosition(index, xyz + [2.9, 0.0, 0.0])
    Chem.MolToPDBFile(pocket, str(folder / "pocket.pdb"))
    path = folder / "complexes.csv"
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["complex", "ligand", "protein", "affinity", "split"])
        for index, smiles in enumerate(_SMILES):
            ligand = folder / f"ligand-{index}.mol"
            Chem.MolToMolFile(Chem.RemoveHs(_structure(smiles, index)), str(ligand))
            split = "train" if index < 6 else "validation" if index < 8 else "test"
            writer.writerow(
                [f"pdb-{index}", ligand.name, "pocket.pdb", 1.25 * index, split]
            )
    return {
        "source": "pdbbind_complex",
        "path": str(path),
        "target_columns": ["affinity"],
        "id_column": "complex",
        "ligand_path_column": "ligand",
        "protein_path_column": "protein",
        "split": "predefined",
        "split_column": "split",
    }


def _run(folder, data, overrides):
    path = folder / "input.yml"
    config = {
        "experiment": {"name": "structures", "seeds": [17], "output_dir": str(folder)},
        "data": data,
        "models": list(overrides),
        "model_overrides": {
            model: {"profile": profile} for model, profile in overrides.items()
        },
        "training": {"max_steps": 1, "batch_size": 3, "device": "cpu"},
    }
    path.write_text(yaml.safe_dump(config), encoding="utf8")
    result = run_benchmark(load_config(path), phase="tune")
    assert not result.failed, result.failed
    assert len(result.completed) == len(overrides)
    return folder / "structures"


@pytest.mark.parametrize("source", ["qm9", "pdbbind_complex"])
def test_native_geometry_lock_binds_consumed_structures(tmp_path, source):
    if source == "qm9":
        data = _qm9(tmp_path)
        profiles = {"mpnn_3d_distance_bins": "typed_ggnn_distance_bins_gated_v1"}
        consumed = tmp_path / "raw/gdb9.sdf"
        inputs = "geometry_supplied"
    else:
        data = _complexes(tmp_path)
        profiles = {
            "potentialnet": "reference_dgl_pdbbind_core_pocket_v1",
            "eqgat": "eqgat_lba_v1",
        }
        consumed = tmp_path / "pocket.pdb"
        inputs = "protein_ligand_complex"
    root = _run(tmp_path, data, profiles)
    plan = json.loads((root / "benchmark_plan.json").read_text(encoding="utf8"))
    assert plan["dataset"]["identity_policy"] != "UNKNOWN"
    assert all(row["entity_id"] for row in plan["dataset"]["records"])
    assert plan["geometry"]["native_count"] == len(_SMILES)
    assert plan["geometry"]["generated_count"] == 0
    for model in profiles:
        assert plan["methods"][model]["comparison"]["inputs"] == inputs
    selection = lock_selection(root)
    original = consumed.read_bytes()
    consumed.write_bytes(original + b"\n")
    with pytest.raises(ProvenanceError, match="Dataset content/cohort changed"):
        evaluate_locked(selection)
    consumed.write_bytes(original)
    result = evaluate_locked(selection)
    assert result.completed == len(profiles) and result.failed == 0
    summary = json.loads(result.summary_path.read_text(encoding="utf8"))
    assert all(row["sample_count"] == 2 for row in summary["runs"])
    assert len({row["support_id"] for row in summary["runs"]}) == 1
    if source == "pdbbind_complex":
        assert len(summary["comparisons"]["pairs"]) == 1


def test_qm9_rejects_coordinate_drift_beyond_sdf_rounding(tmp_path):
    from molgnn.datasets.qm9 import QM9DatasetError, QM9MolecularDataset

    _qm9(tmp_path)
    dataset = QM9MolecularDataset(tmp_path, target_columns=["gap"])
    record = dataset._source.get(0)
    record.pos[0, 1] += 1e-4
    with pytest.raises(QM9DatasetError, match="coordinate mismatch"):
        dataset[0]


def test_sdf_atom_order_in_chemical_features(tmp_path):
    from molgnn.datasets.qm9 import QM9MolecularDataset
    from molgnn.models.chemprop_151 import add_features
    from molgnn.models.hignn_2023.features import add_hignn_features
    from molgnn.transforms.native_features import native_graph

    _qm9(tmp_path)
    data = QM9MolecularDataset(tmp_path, target_columns=["gap"])[0]
    molecule, _ = native_graph(data)
    assert molecule.GetAtomWithIdx(0).GetSymbol() == "O"
    assert molecule.GetNumAtoms() > Chem.MolFromSmiles(data.smiles).GetNumAtoms()
    aligned = data.clone()
    aligned.smiles = "CCO"
    for graph in (data, aligned):
        views = add_features(graph, namespace="grover", descriptors=False)
        assert views.grover_x[0, 7] == 1
        assert views.grover_x[0, -10] == 1
        assert views.grover_x[2, -10] == 0
        assert views.grover_x.shape[0] == graph.pos.shape[0]
        assert torch.equal(
            views.grover_x,
            add_features(data, namespace="grover", descriptors=False).grover_x,
        )
        hierarchy = add_hignn_features(graph)
        assert hierarchy.hignn_x.shape[0] == graph.pos.shape[0]
